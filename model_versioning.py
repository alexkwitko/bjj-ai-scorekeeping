"""
Model Versioning System
Manages different versions of gesture recognition models
"""

import os
import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import logging
import tensorflow as tf
from tensorflow import keras
import pickle

@dataclass
class ModelVersion:
    """Represents a model version"""
    version: str
    created_at: str
    model_path: str
    weights_path: str
    metadata_path: str
    training_data_hash: str
    validation_accuracy: float
    training_samples: int
    architecture_hash: str
    parent_version: Optional[str] = None
    tags: List[str] = None
    notes: str = ""
    is_active: bool = False
    file_size_mb: float = 0.0
    training_time_minutes: float = 0.0

@dataclass
class ModelMetrics:
    """Performance metrics for a model version"""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: List[List[int]]
    per_class_accuracy: Dict[str, float]
    inference_time_ms: float
    memory_usage_mb: float
    validation_date: str

class ModelVersionManager:
    """
    Manages versioning of gesture recognition models
    Tracks performance, lineage, and deployment history
    """
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        # Version storage
        self.versions_dir = self.models_dir / "versions"
        self.versions_dir.mkdir(exist_ok=True)
        
        # Metadata storage
        self.metadata_file = self.models_dir / "model_registry.json"
        
        self.logger = logging.getLogger(__name__)
        
        # Load existing versions
        self.versions = self._load_version_registry()
        
        # Current active version
        self.active_version = self._get_active_version()
    
    def create_version(self, model: keras.Model, training_data: Dict, 
                      validation_metrics: ModelMetrics, 
                      version_tag: str = "auto", 
                      notes: str = "",
                      parent_version: str = None) -> str:
        """
        Create a new model version
        
        Args:
            model: Trained Keras model
            training_data: Training data information
            validation_metrics: Model performance metrics
            version_tag: Version tag (auto-generated if "auto")
            notes: Version notes
            parent_version: Parent version for lineage tracking
            
        Returns:
            Version identifier string
        """
        
        try:
            # Generate version identifier
            if version_tag == "auto":
                version_id = self._generate_version_id()
            else:
                version_id = version_tag
            
            # Check if version already exists
            if version_id in self.versions:
                raise ValueError(f"Version {version_id} already exists")
            
            # Create version directory
            version_dir = self.versions_dir / version_id
            version_dir.mkdir(exist_ok=True)
            
            # Save model files
            model_path = version_dir / "model.h5"
            weights_path = version_dir / "weights.h5"
            metadata_path = version_dir / "metadata.json"
            
            model.save(model_path)
            model.save_weights(weights_path)
            
            # Generate hashes for reproducibility
            training_data_hash = self._hash_training_data(training_data)
            architecture_hash = self._hash_model_architecture(model)
            
            # Calculate file size
            file_size_mb = sum(f.stat().st_size for f in version_dir.rglob('*') if f.is_file()) / (1024 * 1024)
            
            # Create version object
            version = ModelVersion(
                version=version_id,
                created_at=datetime.now().isoformat(),
                model_path=str(model_path),
                weights_path=str(weights_path),
                metadata_path=str(metadata_path),
                training_data_hash=training_data_hash,
                validation_accuracy=validation_metrics.accuracy,
                training_samples=training_data.get('sample_count', 0),
                architecture_hash=architecture_hash,
                parent_version=parent_version,
                tags=training_data.get('tags', []),
                notes=notes,
                is_active=False,  # Not active by default
                file_size_mb=file_size_mb,
                training_time_minutes=training_data.get('training_time_minutes', 0.0)
            )
            
            # Save version metadata
            version_metadata = {
                'version_info': asdict(version),
                'training_data': training_data,
                'validation_metrics': asdict(validation_metrics),
                'model_config': model.get_config() if hasattr(model, 'get_config') else {},
                'keras_version': tf.__version__
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(version_metadata, f, indent=2)
            
            # Add to version registry
            self.versions[version_id] = version
            self._save_version_registry()
            
            self.logger.info(f"Created model version {version_id} with accuracy {validation_metrics.accuracy:.3f}")
            return version_id
            
        except Exception as e:
            self.logger.error(f"Error creating model version: {e}")
            raise
    
    def load_version(self, version_id: str) -> Optional[keras.Model]:
        """
        Load a specific model version
        
        Args:
            version_id: Version to load
            
        Returns:
            Loaded Keras model or None if not found
        """
        
        if version_id not in self.versions:
            self.logger.error(f"Version {version_id} not found")
            return None
        
        try:
            version = self.versions[version_id]
            model = keras.models.load_model(version.model_path)
            
            self.logger.info(f"Loaded model version {version_id}")
            return model
            
        except Exception as e:
            self.logger.error(f"Error loading version {version_id}: {e}")
            return None
    
    def set_active_version(self, version_id: str) -> bool:
        """
        Set a version as the active/deployed version
        
        Args:
            version_id: Version to activate
            
        Returns:
            True if successful
        """
        
        if version_id not in self.versions:
            self.logger.error(f"Version {version_id} not found")
            return False
        
        try:
            # Deactivate current active version
            if self.active_version:
                self.versions[self.active_version].is_active = False
            
            # Activate new version
            self.versions[version_id].is_active = True
            self.active_version = version_id
            
            # Create symlink to active model
            active_model_path = self.models_dir / "active_model.h5"
            if active_model_path.exists() or active_model_path.is_symlink():
                active_model_path.unlink()
            
            target_model = Path(self.versions[version_id].model_path)
            active_model_path.symlink_to(target_model.resolve())
            
            self._save_version_registry()
            
            self.logger.info(f"Activated model version {version_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error activating version {version_id}: {e}")
            return False
    
    def get_active_model(self) -> Optional[keras.Model]:
        """Get the currently active model"""
        
        if not self.active_version:
            self.logger.warning("No active model version set")
            return None
        
        return self.load_version(self.active_version)
    
    def compare_versions(self, version1: str, version2: str) -> Dict:
        """
        Compare two model versions
        
        Returns:
            Comparison results
        """
        
        if version1 not in self.versions or version2 not in self.versions:
            return {'error': 'One or both versions not found'}
        
        v1 = self.versions[version1]
        v2 = self.versions[version2]
        
        # Load detailed metrics
        v1_metrics = self._load_version_metrics(version1)
        v2_metrics = self._load_version_metrics(version2)
        
        comparison = {
            'version_1': {
                'id': version1,
                'accuracy': v1.validation_accuracy,
                'training_samples': v1.training_samples,
                'created_at': v1.created_at,
                'file_size_mb': v1.file_size_mb,
                'training_time': v1.training_time_minutes
            },
            'version_2': {
                'id': version2,
                'accuracy': v2.validation_accuracy,
                'training_samples': v2.training_samples,
                'created_at': v2.created_at,
                'file_size_mb': v2.file_size_mb,
                'training_time': v2.training_time_minutes
            },
            'improvements': {
                'accuracy_delta': v2.validation_accuracy - v1.validation_accuracy,
                'sample_count_delta': v2.training_samples - v1.training_samples,
                'size_delta_mb': v2.file_size_mb - v1.file_size_mb,
                'training_time_delta': v2.training_time_minutes - v1.training_time_minutes
            },
            'recommendation': self._get_version_recommendation(v1, v2, v1_metrics, v2_metrics)
        }
        
        # Add detailed metrics if available
        if v1_metrics and v2_metrics:
            comparison['detailed_metrics'] = {
                'precision_delta': v2_metrics.precision - v1_metrics.precision,
                'recall_delta': v2_metrics.recall - v1_metrics.recall,
                'f1_delta': v2_metrics.f1_score - v1_metrics.f1_score,
                'inference_time_delta': v2_metrics.inference_time_ms - v1_metrics.inference_time_ms
            }
        
        return comparison
    
    def get_version_lineage(self, version_id: str) -> List[str]:
        """Get the lineage (ancestry) of a version"""
        
        if version_id not in self.versions:
            return []
        
        lineage = [version_id]
        current = self.versions[version_id]
        
        while current.parent_version:
            if current.parent_version in self.versions:
                lineage.append(current.parent_version)
                current = self.versions[current.parent_version]
            else:
                break
        
        return lineage
    
    def delete_version(self, version_id: str, force: bool = False) -> bool:
        """
        Delete a model version
        
        Args:
            version_id: Version to delete
            force: Force deletion even if it's the active version
            
        Returns:
            True if successful
        """
        
        if version_id not in self.versions:
            self.logger.error(f"Version {version_id} not found")
            return False
        
        version = self.versions[version_id]
        
        # Prevent deletion of active version unless forced
        if version.is_active and not force:
            self.logger.error(f"Cannot delete active version {version_id} without force=True")
            return False
        
        try:
            # Remove version directory
            version_dir = Path(version.model_path).parent
            if version_dir.exists():
                shutil.rmtree(version_dir)
            
            # Remove from registry
            del self.versions[version_id]
            
            # Update active version if needed
            if version.is_active:
                self.active_version = None
            
            self._save_version_registry()
            
            self.logger.info(f"Deleted model version {version_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error deleting version {version_id}: {e}")
            return False
    
    def get_version_summary(self) -> Dict:
        """Get summary of all versions"""
        
        summary = {
            'total_versions': len(self.versions),
            'active_version': self.active_version,
            'total_storage_mb': sum(v.file_size_mb for v in self.versions.values()),
            'version_list': []
        }
        
        # Sort versions by creation date (newest first)
        sorted_versions = sorted(
            self.versions.items(),
            key=lambda x: x[1].created_at,
            reverse=True
        )
        
        for version_id, version in sorted_versions:
            summary['version_list'].append({
                'version': version_id,
                'accuracy': version.validation_accuracy,
                'samples': version.training_samples,
                'created_at': version.created_at,
                'is_active': version.is_active,
                'size_mb': version.file_size_mb,
                'parent': version.parent_version,
                'tags': version.tags or [],
                'notes': version.notes[:100] + '...' if len(version.notes) > 100 else version.notes
            })
        
        return summary
    
    def cleanup_old_versions(self, keep_count: int = 5, 
                           keep_active: bool = True,
                           keep_tagged: bool = True) -> Dict:
        """
        Clean up old model versions to save space
        
        Args:
            keep_count: Number of recent versions to keep
            keep_active: Keep active version
            keep_tagged: Keep versions with tags
            
        Returns:
            Cleanup results
        """
        
        # Sort versions by creation date
        sorted_versions = sorted(
            self.versions.items(),
            key=lambda x: x[1].created_at,
            reverse=True
        )
        
        versions_to_delete = []
        versions_kept = []
        
        for i, (version_id, version) in enumerate(sorted_versions):
            should_keep = False
            reason = []
            
            # Keep recent versions
            if i < keep_count:
                should_keep = True
                reason.append('recent')
            
            # Keep active version
            if keep_active and version.is_active:
                should_keep = True
                reason.append('active')
            
            # Keep tagged versions
            if keep_tagged and version.tags:
                should_keep = True
                reason.append('tagged')
            
            if should_keep:
                versions_kept.append({
                    'version': version_id,
                    'reason': reason
                })
            else:
                versions_to_delete.append(version_id)
        
        # Delete old versions
        deleted_count = 0
        deleted_space_mb = 0.0
        
        for version_id in versions_to_delete:
            version = self.versions[version_id]
            deleted_space_mb += version.file_size_mb
            
            if self.delete_version(version_id, force=False):
                deleted_count += 1
        
        results = {
            'deleted_versions': deleted_count,
            'deleted_space_mb': deleted_space_mb,
            'kept_versions': len(versions_kept),
            'kept_details': versions_kept,
            'total_versions_after': len(self.versions)
        }
        
        self.logger.info(f"Cleanup completed: deleted {deleted_count} versions, freed {deleted_space_mb:.1f}MB")
        return results
    
    def _generate_version_id(self) -> str:
        """Generate a unique version identifier"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        counter = 1
        
        while f"v{timestamp}_{counter:03d}" in self.versions:
            counter += 1
        
        return f"v{timestamp}_{counter:03d}"
    
    def _hash_training_data(self, training_data: Dict) -> str:
        """Create hash of training data for reproducibility"""
        
        # Create a deterministic hash of training data info
        hash_data = {
            'sample_count': training_data.get('sample_count', 0),
            'data_sources': sorted(training_data.get('data_sources', [])),
            'preprocessing': training_data.get('preprocessing', {}),
            'augmentation': training_data.get('augmentation', {})
        }
        
        hash_str = json.dumps(hash_data, sort_keys=True)
        return hashlib.sha256(hash_str.encode()).hexdigest()[:16]
    
    def _hash_model_architecture(self, model: keras.Model) -> str:
        """Create hash of model architecture"""
        
        try:
            config = model.get_config()
            config_str = json.dumps(config, sort_keys=True)
            return hashlib.sha256(config_str.encode()).hexdigest()[:16]
        except:
            # Fallback to model summary
            return hashlib.sha256(str(model.summary()).encode()).hexdigest()[:16]
    
    def _load_version_metrics(self, version_id: str) -> Optional[ModelMetrics]:
        """Load detailed metrics for a version"""
        
        if version_id not in self.versions:
            return None
        
        try:
            metadata_path = self.versions[version_id].metadata_path
            with open(metadata_path, 'r') as f:
                data = json.load(f)
            
            metrics_data = data.get('validation_metrics', {})
            return ModelMetrics(**metrics_data)
            
        except Exception as e:
            self.logger.debug(f"Could not load metrics for {version_id}: {e}")
            return None
    
    def _get_version_recommendation(self, v1: ModelVersion, v2: ModelVersion,
                                  m1: Optional[ModelMetrics], m2: Optional[ModelMetrics]) -> str:
        """Get recommendation for version selection"""
        
        # Simple accuracy-based recommendation
        accuracy_diff = v2.validation_accuracy - v1.validation_accuracy
        
        if accuracy_diff > 0.02:  # 2% improvement
            return f"Version {v2.version} recommended: {accuracy_diff:.3f} accuracy improvement"
        elif accuracy_diff < -0.01:  # 1% degradation
            return f"Version {v1.version} recommended: {v2.version} shows accuracy regression"
        else:
            # Consider other factors
            if v2.file_size_mb < v1.file_size_mb * 0.8:
                return f"Version {v2.version} recommended: similar accuracy with {((v1.file_size_mb - v2.file_size_mb) / v1.file_size_mb * 100):.1f}% size reduction"
            elif v2.training_samples > v1.training_samples * 1.5:
                return f"Version {v2.version} recommended: trained on significantly more data"
            else:
                return "Similar performance: choose based on specific requirements"
    
    def _load_version_registry(self) -> Dict[str, ModelVersion]:
        """Load version registry from disk"""
        
        if not self.metadata_file.exists():
            return {}
        
        try:
            with open(self.metadata_file, 'r') as f:
                data = json.load(f)
            
            versions = {}
            for version_id, version_data in data.get('versions', {}).items():
                versions[version_id] = ModelVersion(**version_data)
            
            return versions
            
        except Exception as e:
            self.logger.error(f"Error loading version registry: {e}")
            return {}
    
    def _save_version_registry(self):
        """Save version registry to disk"""
        
        try:
            registry_data = {
                'last_updated': datetime.now().isoformat(),
                'versions': {
                    version_id: asdict(version)
                    for version_id, version in self.versions.items()
                }
            }
            
            with open(self.metadata_file, 'w') as f:
                json.dump(registry_data, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error saving version registry: {e}")
    
    def _get_active_version(self) -> Optional[str]:
        """Get the currently active version"""
        
        for version_id, version in self.versions.items():
            if version.is_active:
                return version_id
        
        return None

# Global model version manager
model_versioning = ModelVersionManager()