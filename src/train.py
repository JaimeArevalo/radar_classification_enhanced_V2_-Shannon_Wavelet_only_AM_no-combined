import os
import time
import numpy as np
import logging
from tqdm import tqdm  
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, 
    classification_report,
    accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import json

# Try to import the TensorFlow model, but fall back to the alternative
try:
    from src.model import RadarSignalClassifier
    USE_TENSORFLOW = True
except ImportError:
    from src.model_alternative import SimpleRadarSignalClassifier as RadarSignalClassifier
    USE_TENSORFLOW = False

class ModelTrainer:
    def __init__(self, data_loader):
        """
        Initialize ModelTrainer
        
        Args:
            data_loader (DataLoader): Data loader object with train/test data
        """
        # Set up logger
        self.logger = logging.getLogger('src.train')
        
        # Store data loader
        self.data_loader = data_loader
        
        # Set up results directories
        self.results_dir = 'results'
        self._create_directories()
        
        self.model = None
    
    def _create_directories(self):
        """Create results directories if they don't exist"""
        os.makedirs(os.path.join(self.results_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'plots'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'logs'), exist_ok=True)
    
    def _calculate_class_weights(self, y_train):
        """
        Calcula pesos de clase sofisticados basados en la distribución y complejidad de las señales
        
        Args:
            y_train: Etiquetas de entrenamiento
            
        Returns:
            dict: Pesos de clase
        """
        # Obtener distribución de clases
        unique_classes, class_counts = np.unique(y_train, return_counts=True)
        total_samples = len(y_train)
        
        # Calcular pesos base usando el método inverso de frecuencia
        base_weights = total_samples / (len(unique_classes) * class_counts)
        
        # Ajustar pesos basados en la complejidad de las señales
        complexity_factors = {
            'AM-DSB': 1.2,  # Señales AM más complejas
            'AM-SSB': 1.3,
            'ASK': 1.1,
            'BPSK': 1.4,    # Señales digitales más complejas
            'QPSK': 1.5,
            'FSK': 1.3,
            'PULSED': 1.2,  # Señales pulsadas
            'CW': 1.0       # Señal continua más simple
        }
        
        # Aplicar factores de complejidad
        final_weights = {}
        for i, cls in enumerate(unique_classes):
            # Buscar el factor de complejidad más cercano
            complexity = 1.0
            for key in complexity_factors:
                if key in cls:
                    complexity = complexity_factors[key]
                    break
            
            # Calcular peso final
            final_weights[i] = base_weights[i] * complexity
        
        # Normalizar pesos
        max_weight = max(final_weights.values())
        final_weights = {k: v/max_weight for k, v in final_weights.items()}
        
        self.logger.info(f"Class weights: {final_weights}")
        return final_weights
    
    def _build_model(self, input_shape, num_classes):
        """
        Construye el modelo de red neuronal
        
        Args:
            input_shape: Forma de los datos de entrada
            num_classes: Número de clases
        """
        model = Sequential([
            Dense(256, activation='relu', input_shape=input_shape,
                  kernel_regularizer=tf.keras.regularizers.l2(0.01)),
            BatchNormalization(),
            Dropout(0.4),
            
            Dense(128, activation='relu',
                  kernel_regularizer=tf.keras.regularizers.l2(0.01)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu',
                  kernel_regularizer=tf.keras.regularizers.l2(0.01)),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, epochs=50, batch_size=32, use_class_weights=True, use_early_stopping=True):
        """
        Entrena el modelo con los datos proporcionados
        
        Args:
            epochs: Número de épocas
            batch_size: Tamaño del batch
            use_class_weights: Si se deben usar pesos de clase
            use_early_stopping: Si se debe usar early stopping
        """
        # Preparar datos
        X_train = self.data_loader.X_train
        y_train = self.data_loader.y_train_encoded
        X_val = self.data_loader.X_val
        y_val = self.data_loader.y_val_encoded
        X_test = self.data_loader.X_test
        y_test = self.data_loader.y_test_encoded
        
        # Calcular pesos de clase si se requiere
        class_weights = None
        if use_class_weights:
            class_weights = self._calculate_class_weights(self.data_loader.y_train)
        
        # Construir modelo
        self.model = self._build_model(X_train.shape[1:], len(self.data_loader.class_names))
        
        # Configurar callbacks
        callbacks = []
        if use_early_stopping:
            callbacks.extend([
                EarlyStopping(
                    monitor='val_loss',
                    patience=15,
                    restore_best_weights=True
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=0.00001
                )
            ])
        
        # Entrenar modelo
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluar modelo
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        self.logger.info(f"Test accuracy: {test_accuracy:.4f}")
        
        # Generar predicciones
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Generar matriz de confusión
        cm = confusion_matrix(y_test, y_pred_classes)
        self._plot_confusion_matrix(cm)
        
        # Generar reporte de clasificación
        report = classification_report(
            y_test, y_pred_classes,
            target_names=self.data_loader.class_names,
            output_dict=True
        )
        
        # Guardar resultados
        results = {
            'accuracy': test_accuracy,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'history': history.history
        }
        
        return results
    
    def _plot_confusion_matrix(self, cm):
        """
        Genera y guarda la matriz de confusión
        
        Args:
            cm: Matriz de confusión
        """
        plt.figure(figsize=(12, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.data_loader.class_names,
                   yticklabels=self.data_loader.class_names)
        plt.title('Matriz de Confusión')
        plt.ylabel('Etiqueta Verdadera')
        plt.xlabel('Etiqueta Predicha')
        plt.tight_layout()
        
        # Crear directorio si no existe
        os.makedirs('results/plots', exist_ok=True)
        plt.savefig('results/plots/confusion_matrix.png')
        plt.close()
    
    def analyze_confusion_am_pulsed(self, num_to_plot=10):
        """
        Analiza las confusiones entre señales AM y PULSED
        
        Args:
            num_to_plot: Número de ejemplos a visualizar
        """
        X_test = self.data_loader.X_test
        y_test = self.data_loader.y_test_encoded
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Encontrar confusiones AM -> PULSED y PULSED -> AM
        am_indices = []
        pulsed_indices = []
        
        for i, (true, pred) in enumerate(zip(y_test, y_pred_classes)):
            true_class = self.data_loader.class_names[true]
            pred_class = self.data_loader.class_names[pred]
            
            if 'AM' in true_class and 'PULSED' in pred_class:
                am_indices.append(i)
            elif 'PULSED' in true_class and 'AM' in pred_class:
                pulsed_indices.append(i)
        
        # Visualizar ejemplos
        self._plot_confusion_examples(X_test, y_test, y_pred_classes,
                                    am_indices[:num_to_plot], 'AM_to_PULSED')
        self._plot_confusion_examples(X_test, y_test, y_pred_classes,
                                    pulsed_indices[:num_to_plot], 'PULSED_to_AM')
    
    def _plot_confusion_examples(self, X_test, y_test, y_pred, indices, title):
        """
        Visualiza ejemplos de confusiones
        
        Args:
            X_test: Datos de prueba
            y_test: Etiquetas verdaderas
            y_pred: Predicciones
            indices: Índices de ejemplos a visualizar
            title: Título del gráfico
        """
        if not indices:
            return
        
        plt.figure(figsize=(15, 5 * len(indices)))
        for i, idx in enumerate(indices):
            plt.subplot(len(indices), 1, i+1)
            plt.plot(X_test[idx])
            true_class = self.data_loader.class_names[y_test[idx]]
            pred_class = self.data_loader.class_names[y_pred[idx]]
            plt.title(f'Verdadero: {true_class}, Predicho: {pred_class}')
        
        plt.tight_layout()
        os.makedirs('results/plots', exist_ok=True)
        plt.savefig(f'results/plots/{title}_confusion.png')
        plt.close()
    
    def train_with_cross_validation(self, epochs=50, batch_size=64, cv_splits=5,
                                  use_class_weights=True, use_early_stopping=True):
        """
        Train with cross-validation
        
        Args:
            epochs (int): Number of training epochs
            batch_size (int): Training batch size
            cv_splits (int): Number of cross-validation splits
            use_class_weights (bool): Whether to use class weights
            use_early_stopping (bool): Whether to use early stopping
        
        Returns:
            dict: Cross-validation results
        """
        # Start timing
        start_time = time.time()
        
        # Get data from data loader
        X, y = self.data_loader.X_train, self.data_loader.y_train_encoded
        
        if X is None or y is None:
            self.logger.warning("Data not loaded. Loading data now.")
            self.data_loader.load_data()
            X, y = self.data_loader.X_train, self.data_loader.y_train_encoded
        
        self.logger.info(f"Starting {cv_splits}-fold cross-validation")
        self.logger.info(f"Data shape: {X.shape}, Labels shape: {y.shape}")
        
        # Prepare cross-validation
        skf = StratifiedKFold(
            n_splits=cv_splits, 
            shuffle=True, 
            random_state=42
        )
        
        # Results storage
        cv_results = {
            'accuracies': [],
            'losses': [],
            'reports': [],
            'confusion_matrices': [],
            'histories': []
        }
        
        # Progress bar for cross-validation
        cv_progress = tqdm(
            enumerate(skf.split(X, y)), 
            total=cv_splits,
            desc="Cross-Validation Progress"
        )
        
        # Cross-validation loop
        for fold, (train_index, val_index) in cv_progress:
            self.logger.info(f"\nFold {fold+1}/{cv_splits}")
            
            # Split data
            X_train_fold, X_val_fold = X[train_index], X[val_index]
            y_train_fold, y_val_fold = y[train_index], y[val_index]
            
            self.logger.info(f"Training samples: {len(X_train_fold)}, Validation samples: {len(X_val_fold)}")
            
            # Create model
            model = self._build_model(X_train_fold.shape[1:], len(np.unique(y_train_fold)))
            
            # Train model
            history = model.fit(
                X_train_fold, y_train_fold,
                X_val_fold, y_val_fold,
                epochs=epochs,
                batch_size=batch_size,
                class_weight=self._calculate_class_weights(y_train_fold),
                verbose=1
            )
            
            # Evaluate model
            val_loss, val_accuracy = model.evaluate(X_val_fold, y_val_fold, verbose=0)
            self.logger.info(f"Fold {fold+1} - Validation accuracy: {val_accuracy:.4f}")
            
            # Get predictions
            y_proba = model.predict(X_val_fold)
            y_pred = np.argmax(y_proba, axis=1)
            
            # Generate classification report
            report = classification_report(
                y_val_fold, 
                y_pred, 
                target_names=self.data_loader.get_class_names(),
                output_dict=True
            )
            
            # Compute confusion matrix
            cm = confusion_matrix(y_val_fold, y_pred)
            
            # Store results
            cv_results['accuracies'].append(val_accuracy)
            cv_results['losses'].append(val_loss)
            cv_results['reports'].append(report)
            cv_results['confusion_matrices'].append(cm)
            
            # Handle different history formats (TensorFlow vs. sklearn)
            if USE_TENSORFLOW:
                cv_results['histories'].append(history.history)
            else:
                cv_results['histories'].append(history)
        
        # Calculate overall metrics
        mean_accuracy = np.mean(cv_results['accuracies'])
        std_accuracy = np.std(cv_results['accuracies'])
        
        # Combine confusion matrices
        combined_cm = np.sum(cv_results['confusion_matrices'], axis=0)
        
        # Calculate mean F1 scores per class from reports
        class_names = self.data_loader.get_class_names()
        f1_scores = {cls: [] for cls in class_names}
        
        for report in cv_results['reports']:
            for cls in class_names:
                if cls in report:
                    f1_scores[cls].append(report[cls]['f1-score'])
        
        mean_f1_scores = {cls: np.mean(scores) for cls, scores in f1_scores.items()}
        
        # Train final model on all training data
        self.logger.info("\nTraining final model on all training data")
        final_results = self.train_model(
            epochs=epochs, 
            batch_size=batch_size,
            use_class_weights=use_class_weights,
            use_early_stopping=use_early_stopping
        )
        
        # Calculate total execution time
        execution_time = time.time() - start_time
        
        # Combine results
        results = {
            'cv_accuracies': cv_results['accuracies'],
            'mean_accuracy': mean_accuracy,
            'std_accuracy': std_accuracy,
            'mean_f1_scores': mean_f1_scores,
            'combined_confusion_matrix': combined_cm,
            'cv_reports': cv_results['reports'],
            'final_model_results': final_results,
            'execution_time': execution_time
        }
        
        self.logger.info(f"Cross-validation completed in {execution_time:.2f} seconds")
        self.logger.info(f"Mean accuracy: {mean_accuracy:.4f} ± {std_accuracy:.4f}")
        
        return results
    
    def _plot_training_history(self, history):
        """
        Plot training history (accuracy and loss)
        
        Args:
            history: Training history from model.fit()
        """
        # Create figure and axes
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Get history data
        if USE_TENSORFLOW:
            # TensorFlow history format
            acc = history.history.get('accuracy', [])
            val_acc = history.history.get('val_accuracy', [])
            loss = history.history.get('loss', [])
            val_loss = history.history.get('val_loss', [])
            epochs_range = range(1, len(acc) + 1)
        else:
            # sklearn history format (dictionary)
            acc = history.get('accuracy', [])
            val_acc = history.get('val_accuracy', [])
            loss = history.get('loss', [])
            val_loss = history.get('val_loss', [])
            epochs_range = range(1, len(acc) + 1)
        
        # Plot accuracy
        ax1.plot(epochs_range, acc, label='Training Accuracy')
        ax1.plot(epochs_range, val_acc, label='Validation Accuracy')
        ax1.set_title('Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(epochs_range, loss, label='Training Loss')
        ax2.plot(epochs_range, val_loss, label='Validation Loss')
        ax2.set_title('Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'plots', 'training_history.png'))
        plt.close()
    
    def analyze_am_signals(self):
        """
        Analyze and report metrics specifically for AM signals
        
        Returns:
            dict: AM signal analysis results
        """
        # Get data
        X_test, y_test = self.data_loader.X_test, self.data_loader.y_test
        y_test_encoded = self.data_loader.y_test_encoded
        class_names = self.data_loader.get_class_names()
        
        # Check if data is loaded
        if X_test is None or y_test is None:
            self.logger.warning("Data not loaded. Loading data now.")
            self.data_loader.load_data()
            X_test = self.data_loader.X_test
            y_test = self.data_loader.y_test
            y_test_encoded = self.data_loader.y_test_encoded
            class_names = self.data_loader.get_class_names()
        
        # Check if AM is in class names
        if 'AM_combined' in class_names:
            # Get indices of AM samples
            am_index = list(class_names).index('AM_combined')
            am_indices = np.where(y_test_encoded == am_index)[0]
            
            if len(am_indices) == 0:
                self.logger.warning("No AM signals found in test data")
                return None
            
            # Load model
            model_path = os.path.join(self.results_dir, 'models', 'final_model.h5')
            
            if not os.path.exists(model_path):
                self.logger.warning(f"Model not found at {model_path}")
                return None
            
            # Create model
            model = RadarSignalClassifier(
                input_shape=X_test.shape[1:],
                num_classes=len(class_names)
            )
            
            # Load model weights
            model.load_model(model_path)
            
            # Predict on AM signals
            am_X = X_test[am_indices]
            am_y = y_test_encoded[am_indices]
            
            # Get predictions
            y_proba = model.predict(am_X)
            y_pred = np.argmax(y_proba, axis=1)
            
            # Calculate metrics
            accuracy = accuracy_score(am_y, y_pred)
            
            unique_labels = np.unique(np.concatenate([am_y, y_pred]))
            target_names = [class_names[i] for i in unique_labels]
            
            report = classification_report(
                am_y, 
                y_pred,
                labels=unique_labels,
                target_names=target_names,
                output_dict=True,
                zero_division=0
            )
            
            # Get confusion matrix (binary for AM vs non-AM)
            # We only calculate whether AM predictions are correct
            correct_predictions = np.sum(y_pred == am_y)
            total_predictions = len(am_y)

            # Calculate recall specifically for AM
            recall = correct_predictions / total_predictions if total_predictions > 0 else 0

            # Create results
            results = {
                'accuracy': accuracy,
                'recall': recall,
                'am_count': len(am_indices),
                'correctly_classified': correct_predictions,
                'incorrectly_classified': total_predictions - correct_predictions,
                'classification_report': report
            }

            self.logger.info(f"AM Signal Analysis:")
            self.logger.info(f"  Number of AM signals: {len(am_indices)}")
            self.logger.info(f"  Accuracy on AM signals: {accuracy:.4f}")
            self.logger.info(f"  Recall on AM signals: {recall:.4f}")

            return results
        else:
            self.logger.warning("No 'AM_combined' class found in class names")
            return None