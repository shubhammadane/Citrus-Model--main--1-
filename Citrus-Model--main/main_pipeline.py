"""
Main Pipeline Orchestrator for CitrusDiff-ViT
Complete end-to-end execution: Data → Diffusion → Training → Evaluation
"""

import sys
import os
from pathlib import Path
import yaml
import torch
import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_preprocessing import (
    DataPreprocessor, create_stratified_split, create_dataloaders
)
from src.diffusion_generator import DiffusionSyntheticGenerator
from src.model import CitrusDiffViT, create_loss_function
from src.training import CitrusDiffViTModule, create_trainer
from src.evaluation import ModelEvaluator, generate_gradcam_visualizations

console = Console()


class CitrusDiffViTPipeline:
    """
    Complete pipeline orchestrator
    Manages all phases of the training and evaluation process
    """
    
    def __init__(self, config_path: str):
        """
        Initialize pipeline with configuration
        
        Args:
            config_path: Path to config.yaml
        """
        console.print("\n[bold cyan]═══════════════════════════════════════[/bold cyan]")
        console.print("[bold cyan]    CitrusDiff-ViT Pipeline v1.0    [/bold cyan]")
        console.print("[bold cyan]═══════════════════════════════════════[/bold cyan]\n")
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        console.print(f"[green]✓[/green] Loaded configuration from {config_path}")
        
        # Set random seeds for reproducibility
        self.seed = self.config['data']['seed']
        self._set_seeds()
        
        # Create output directories
        self.output_dir = Path(self.config['data']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results_dir = self.output_dir / "results"
        self.results_dir.mkdir(exist_ok=True)
        
        self.visualizations_dir = self.results_dir / "visualizations"
        self.visualizations_dir.mkdir(exist_ok=True)
        
        console.print(f"[green]✓[/green] Created output directories")
        
        # Initialize components
        self.preprocessor = DataPreprocessor(self.config)
        
        console.print("\n[bold green]Pipeline initialized successfully![/bold green]\n")
    
    def _set_seeds(self):
        """Set all random seeds for reproducibility"""
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)
        import random
        random.seed(self.seed)
        
        # PyTorch deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        console.print(f"[green]✓[/green] Set random seed: {self.seed}")
    
    def phase_1_data_preprocessing(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Phase 1: Data Loading and Preprocessing
        Returns train, val, test DataFrames
        """
        console.print("\n[bold cyan]═══ PHASE 1: DATA PREPROCESSING ═══[/bold cyan]\n")
        
        # Analyze dataset
        image_dir = Path(self.config['data']['root_dir'])
        
        if not image_dir.exists():
            console.print(f"[red]✗[/red] Dataset directory not found: {image_dir}")
            console.print("[yellow]⚠ Please ensure your dataset is organized as:[/yellow]")
            console.print("[yellow]  root_dir/[/yellow]")
            console.print("[yellow]    ├── Canker/[/yellow]")
            console.print("[yellow]    ├── Black_Spot/[/yellow]")
            console.print("[yellow]    ├── Greening/[/yellow]")
            console.print("[yellow]    ├── Healthy/[/yellow]")
            console.print("[yellow]    ├── Leaf_Blast/[/yellow]")
            console.print("[yellow]    └── Melanose/[/yellow]")
            raise FileNotFoundError(f"Dataset not found at {image_dir}")
        
        df = self.preprocessor.analyze_dataset(
            image_dir,
            save_dir=self.visualizations_dir
        )
        
        # Save metadata
        df.to_csv(self.output_dir / 'dataset_metadata.csv', index=False)
        console.print(f"[green]✓[/green] Saved metadata to dataset_metadata.csv")
        
        # Create splits
        train_df, val_df, test_df = create_stratified_split(df, self.config)
        
        # Save splits
        train_df.to_csv(self.output_dir / 'train_split.csv', index=False)
        val_df.to_csv(self.output_dir / 'val_split.csv', index=False)
        test_df.to_csv(self.output_dir / 'test_split.csv', index=False)
        
        console.print("[bold green]✓ Phase 1 Complete[/bold green]\n")
        
        return train_df, val_df, test_df
    
    def phase_2_synthetic_generation(
        self,
        train_df: pd.DataFrame,
        skip_if_exists: bool = True
    ) -> Path:
        """
        Phase 2: Generate Synthetic Images using Diffusion
        Returns path to synthetic images directory
        """
        console.print("\n[bold cyan]═══ PHASE 2: SYNTHETIC DATA GENERATION ═══[/bold cyan]\n")
        
        synthetic_dir = self.output_dir / "synthetic"
        
        # Check if already generated
        if skip_if_exists and synthetic_dir.exists():
            existing_count = sum(1 for _ in synthetic_dir.rglob("*.png"))
            if existing_count > 0:
                console.print(f"[yellow]⚠ Found {existing_count} existing synthetic images[/yellow]")
                console.print(f"[yellow]⚠ Skipping generation (set skip_if_exists=False to regenerate)[/yellow]")
                return synthetic_dir
        
        # Initialize generator
        generator = DiffusionSyntheticGenerator(self.config)
        
        # Generate balanced dataset
        synthetic_dir = generator.generate_balanced_dataset(
            train_df,
            self.output_dir,
            target_samples_per_class=self.config['diffusion']['num_synthetic_per_class']
        )
        
        console.print("[bold green]✓ Phase 2 Complete[/bold green]\n")
        
        return synthetic_dir
    
    def phase_3_create_dataloaders(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        synthetic_dir: Optional[Path] = None
    ):
        """
        Phase 3: Create DataLoaders with optional synthetic augmentation
        """
        console.print("\n[bold cyan]═══ PHASE 3: CREATE DATALOADERS ═══[/bold cyan]\n")
        
        # Merge synthetic data with training set
        if synthetic_dir is not None and synthetic_dir.exists():
            console.print("[cyan]Merging synthetic images with training set...[/cyan]")
            
            synthetic_data = []
            for class_idx, class_name in enumerate(self.config['data']['class_names']):
                class_dir = synthetic_dir / class_name.replace(" ", "_")
                if class_dir.exists():
                    synthetic_images = list(class_dir.glob("*.png"))
                    for img_path in synthetic_images:
                        synthetic_data.append({
                            'path': str(img_path),
                            'class_name': class_name,
                            'class_idx': class_idx,
                            'is_synthetic': True
                        })
            
            synthetic_df = pd.DataFrame(synthetic_data)
            console.print(f"[green]✓[/green] Found {len(synthetic_df)} synthetic images")
            
            # Merge with training data
            train_df_augmented = pd.concat([train_df, synthetic_df], ignore_index=True)
            console.print(f"[green]✓[/green] Augmented training set: {len(train_df)} → {len(train_df_augmented)} images")
        else:
            train_df_augmented = train_df
            console.print("[yellow]⚠ No synthetic data found, using original training set only[/yellow]")
        
        # Create dataloaders
        train_loader, val_loader, test_loader = create_dataloaders(
            train_df_augmented,
            val_df,
            test_df,
            self.config,
            self.preprocessor
        )
        
        console.print("[bold green]✓ Phase 3 Complete[/bold green]\n")
        
        return train_loader, val_loader, test_loader
    
    def phase_4_training(
        self,
        train_loader,
        val_loader,
        resume_from_checkpoint: Optional[str] = None
    ):
        """
        Phase 4: Train the CitrusDiff-ViT model
        """
        console.print("\n[bold cyan]═══ PHASE 4: MODEL TRAINING ═══[/bold cyan]\n")
        
        # Create model
        model = CitrusDiffViT(self.config)
        
        # Calculate number of training steps for scheduler
        num_training_steps = len(train_loader) * self.config['training']['max_epochs']
        
        # Create Lightning module
        pl_module = CitrusDiffViTModule(
            model,
            self.config,
            num_training_steps=num_training_steps
        )
        
        # Create trainer
        trainer = create_trainer(self.config)
        
        # Train
        console.print("\n[bold yellow]Starting training...[/bold yellow]\n")
        
        trainer.fit(
            pl_module,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=resume_from_checkpoint
        )
        
        console.print("\n[bold green]✓ Phase 4 Complete - Training Finished[/bold green]\n")
        
        return pl_module, trainer
    
    def phase_5_evaluation(
        self,
        pl_module: CitrusDiffViTModule,
        test_loader,
        baseline_results: Optional[Dict] = None
    ) -> Dict:
        """
        Phase 5: Comprehensive Evaluation and Explainability
        """
        console.print("\n[bold cyan]═══ PHASE 5: MODEL EVALUATION ═══[/bold cyan]\n")
        
        # Create evaluator
        evaluator = ModelEvaluator(
            self.config,
            self.config['data']['class_names']
        )
        
        # Evaluate model
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        results = evaluator.evaluate_model(
            pl_module.model,
            test_loader,
            device=device
        )
        
        # Save results
        results_summary = {
            'accuracy': float(results['accuracy']),
            'precision_macro': float(results['precision_macro']),
            'recall_macro': float(results['recall_macro']),
            'f1_macro': float(results['f1_macro']),
            'timestamp': datetime.now().isoformat()
        }
        
        # Add per-class results
        for i, class_name in enumerate(self.config['data']['class_names']):
            results_summary[f'{class_name}_precision'] = float(results['per_class_precision'][i])
            results_summary[f'{class_name}_recall'] = float(results['per_class_recall'][i])
            results_summary[f'{class_name}_f1'] = float(results['per_class_f1'][i])
        
        # Save to file
        results_df = pd.DataFrame([results_summary])
        results_df.to_csv(self.results_dir / 'evaluation_results.csv', index=False)
        
        # Plot visualizations
        evaluator.plot_confusion_matrix(
            results,
            save_path=self.visualizations_dir / 'confusion_matrix.png'
        )
        
        evaluator.plot_per_class_metrics(
            results,
            save_path=self.visualizations_dir / 'per_class_metrics.png'
        )
        
        # McNemar's test if baseline provided
        if baseline_results is not None:
            mcnemar_results = evaluator.mcnemar_test(
                baseline_results['predictions'],
                results['predictions'],
                results['targets']
            )
            
            # Save McNemar results
            mcnemar_df = pd.DataFrame([{
                'baseline_accuracy': mcnemar_results['baseline_accuracy'],
                'proposed_accuracy': mcnemar_results['proposed_accuracy'],
                'improvement': mcnemar_results['improvement'],
                'chi_square_statistic': mcnemar_results['statistic'],
                'p_value': mcnemar_results['p_value'],
                'significant': mcnemar_results['significant']
            }])
            mcnemar_df.to_csv(self.results_dir / 'mcnemar_test.csv', index=False)
        
        # Grad-CAM visualizations
        if self.config['explainability']['enabled']:
            console.print("\n[cyan]Generating Grad-CAM visualizations...[/cyan]")
            generate_gradcam_visualizations(
                pl_module.model,
                test_loader,
                self.config['data']['class_names'],
                self.visualizations_dir / 'gradcam',
                device=device
            )
        
        console.print("\n[bold green]✓ Phase 5 Complete - Evaluation Finished[/bold green]\n")
        
        return results
    
    def run_complete_pipeline(
        self,
        use_synthetic: bool = True,
        resume_training: Optional[str] = None
    ):
        """
        Run the complete end-to-end pipeline
        
        Args:
            use_synthetic: Whether to generate and use synthetic data
            resume_training: Path to checkpoint to resume from
        """
        start_time = datetime.now()
        
        console.print(f"\n[bold]Pipeline Start Time:[/bold] {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        try:
            # Phase 1: Data Preprocessing
            train_df, val_df, test_df = self.phase_1_data_preprocessing()
            
            # Phase 2: Synthetic Generation (optional)
            synthetic_dir = None
            if use_synthetic:
                synthetic_dir = self.phase_2_synthetic_generation(train_df)
            
            # Phase 3: Create DataLoaders
            train_loader, val_loader, test_loader = self.phase_3_create_dataloaders(
                train_df, val_df, test_df, synthetic_dir
            )
            
            # Phase 4: Training
            pl_module, trainer = self.phase_4_training(
                train_loader, val_loader, resume_training
            )
            
            # Phase 5: Evaluation
            results = self.phase_5_evaluation(pl_module, test_loader)
            
            # Summary
            end_time = datetime.now()
            duration = end_time - start_time
            
            console.print("\n[bold cyan]═══════════════════════════════════════[/bold cyan]")
            console.print("[bold green]    PIPELINE COMPLETED SUCCESSFULLY    [/bold green]")
            console.print("[bold cyan]═══════════════════════════════════════[/bold cyan]\n")
            
            console.print(f"[bold]Total Duration:[/bold] {duration}")
            console.print(f"[bold]Final Test Accuracy:[/bold] {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
            console.print(f"[bold]Results saved to:[/bold] {self.results_dir}\n")
            
            return results
            
        except Exception as e:
            console.print(f"\n[bold red]✗ Pipeline failed with error:[/bold red]")
            console.print(f"[red]{str(e)}[/red]\n")
            raise


def main():
    """Main entry point"""
    
    # Parse arguments (simple version)
    import argparse
    
    parser = argparse.ArgumentParser(description='CitrusDiff-ViT Pipeline')
    parser.add_argument(
        '--config',
        type=str,
        default='/home/claude/citrusdiff_vit/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--no-synthetic',
        action='store_true',
        help='Skip synthetic data generation (baseline model)'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    parser.add_argument(
        '--phase',
        type=str,
        choices=['all', 'data', 'synthetic', 'train', 'eval'],
        default='all',
        help='Which phase to run'
    )
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = CitrusDiffViTPipeline(args.config)
    
    # Run specified phase(s)
    if args.phase == 'all':
        pipeline.run_complete_pipeline(
            use_synthetic=not args.no_synthetic,
            resume_training=args.resume
        )
    elif args.phase == 'data':
        pipeline.phase_1_data_preprocessing()
    elif args.phase == 'synthetic':
        train_df = pd.read_csv(pipeline.output_dir / 'train_split.csv')
        pipeline.phase_2_synthetic_generation(train_df, skip_if_exists=False)
    # Add other phase handlers as needed
    
    console.print("\n[bold green]Done![/bold green]\n")


if __name__ == "__main__":
    main()
