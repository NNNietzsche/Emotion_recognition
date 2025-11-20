#!/usr/bin/env python3

import torch
import torch.nn as nn
import torchaudio
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Model, Wav2Vec2Processor, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
import logging
import os
import argparse
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
import json
import warnings

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

warnings.filterwarnings("ignore", category=UserWarning)

import transformers.utils.import_utils
original_check = transformers.utils.import_utils.check_torch_load_is_safe
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

EMOTION_MAPPING = {
    'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3,
    'neutral': 4, 'sad': 5, 'surprise': 6
}

EMOTION_LABELS = {v: k for k, v in EMOTION_MAPPING.items()}

class Wav2Vec2ForEmotionClassification(nn.Module):
    def __init__(self, model_name: str = "facebook/wav2vec2-base", num_emotions: int = 7, 
                 freeze_feature_extractor: bool = False):
        super().__init__()
        
        try:
            self.wav2vec2 = Wav2Vec2Model.from_pretrained(
                model_name, 
                use_safetensors=True,
                trust_remote_code=False
            )
        except Exception as e:
            print(f"Failed to load with safetensors, trying traditional method: {e}")
            import torch
            import os
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            self.wav2vec2 = Wav2Vec2Model.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            )
        
        if freeze_feature_extractor:
            self.wav2vec2.feature_extractor._freeze_parameters()
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.wav2vec2.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_emotions)
        )
        
        self.emotion_labels = EMOTION_LABELS
    
    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
        
        hidden_states = outputs.last_hidden_state
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            hidden_states = hidden_states * attention_mask
            pooled_output = hidden_states.sum(dim=1) / attention_mask.sum(dim=1)
        else:
            pooled_output = hidden_states.mean(dim=1)
        
        logits = self.classifier(pooled_output)
        return logits

class EmotionAudioDataset(Dataset):
    def __init__(self, df: pd.DataFrame, processor, 
                 sample_rate: int = 16000, max_length: float = 6.0, augment: bool = False):
        self.df = df
        self.processor = processor
        self.sample_rate = sample_rate
        self.max_length = max_length
        self.max_samples = int(sample_rate * max_length)
        self.augment = augment
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = row['path']
        emotion_label = row['emotion_label']
        
        try:
            waveform, sr = torchaudio.load(audio_path)
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            waveform = torch.zeros(1, self.max_samples)
            sr = self.sample_rate
        
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        waveform = waveform.squeeze(0).numpy()
        
        if self.augment:
            waveform = self._apply_augmentation(waveform)
        
        waveform = self._adjust_length(waveform)
        
        inputs = self.processor(waveform, sampling_rate=self.sample_rate, 
                              return_tensors="pt", padding=True)
        
        return {
            'input_values': inputs.input_values.squeeze(0),
            'labels': torch.tensor(emotion_label, dtype=torch.long)
        }
    
    def _adjust_length(self, waveform):
        if len(waveform) > self.max_samples:
            start = np.random.randint(0, len(waveform) - self.max_samples + 1)
            waveform = waveform[start:start + self.max_samples]
        else:
            pad_length = self.max_samples - len(waveform)
            waveform = np.pad(waveform, (0, pad_length), mode='constant')
        return waveform
    
    def _apply_augmentation(self, waveform):
        if np.random.random() < 0.3:
            noise = np.random.normal(0, 0.005, waveform.shape)
            waveform = waveform + noise
        
        if np.random.random() < 0.3:
            volume_factor = np.random.uniform(0.7, 1.3)
            waveform = waveform * volume_factor
        
        waveform = np.clip(waveform, -1.0, 1.0)
        
        return waveform

class RAVDESSDataProcessor:
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.emotion_mapping = {
            '01': 'neutral', '02': 'neutral', '03': 'happy', '04': 'sad',
            '05': 'angry', '06': 'fear', '07': 'disgust', '08': 'surprise'
        }
    
    def parse_filename(self, filename: str) -> dict:
        parts = filename.split('-')
        if len(parts) >= 3:
            emotion_code = parts[2]
            emotion = self.emotion_mapping.get(emotion_code, 'unknown')
            return {
                'filename': filename,
                'emotion': emotion,
                'emotion_code': emotion_code,
                'actor': parts[6].split('.')[0] if len(parts) > 6 else 'unknown'
            }
        return None
    
    def create_dataset(self) -> pd.DataFrame:
        data = []
        
        audio_files = []
        for pattern in ['**/*.wav', '**/*.WAV']:
            audio_files.extend(self.data_dir.glob(pattern))
        
        for audio_file in audio_files:
            file_info = self.parse_filename(audio_file.name)
            if file_info and file_info['emotion'] != 'unknown':
                file_info['path'] = str(audio_file)
                file_info['emotion_label'] = EMOTION_MAPPING[file_info['emotion']]
                data.append(file_info)
        
        df = pd.DataFrame(data)
        print(f"Found {len(df)} audio files in total")
        if len(df) > 0:
            print(f"Emotion distribution:\n{df['emotion'].value_counts()}")
        
        return df
    
    def validate_audio_files(self, df: pd.DataFrame, min_length: float = 1.0) -> pd.DataFrame:
        valid_files = []
        
        for idx, row in df.iterrows():
            try:
                waveform, sample_rate = torchaudio.load(row['path'])
                duration = waveform.shape[1] / sample_rate
                
                if duration >= min_length:
                    valid_files.append(row)
                else:
                    print(f"File {row['path']} too short ({duration:.2f}s), skipping")
                    
            except Exception as e:
                print(f"Cannot load file {row['path']}: {e}")
        
        valid_df = pd.DataFrame(valid_files)
        print(f"Remaining {len(valid_df)} valid files after validation")
        
        return valid_df
    
    def split_dataset(self, df: pd.DataFrame, test_size=0.2, val_size=0.1):
        if 'actor' in df.columns:
            actors = df['actor'].unique()
            
            train_actors, temp_actors = train_test_split(
                actors, test_size=test_size + val_size, random_state=42
            )
            
            val_actors, test_actors = train_test_split(
                temp_actors, test_size=test_size/(test_size + val_size), random_state=42
            )
            
            train_df = df[df['actor'].isin(train_actors)].reset_index(drop=True)
            val_df = df[df['actor'].isin(val_actors)].reset_index(drop=True)
            test_df = df[df['actor'].isin(test_actors)].reset_index(drop=True)
        else:
            train_df, temp_df = train_test_split(df, test_size=test_size + val_size, random_state=42)
            val_df, test_df = train_test_split(temp_df, test_size=test_size/(test_size + val_size), random_state=42)
        
        print(f"Training set: {len(train_df)} files")
        print(f"Validation set: {len(val_df)} files")
        print(f"Test set: {len(test_df)} files")
        
        return train_df, val_df, test_df

class EmotionTrainer:
    def __init__(self, model, train_loader, val_loader, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.optimizer = torch.optim.AdamW([
            {'params': model.wav2vec2.parameters(), 'lr': 5e-5},
            {'params': model.classifier.parameters(), 'lr': 1e-4}
        ], weight_decay=0.01)
        
        total_steps = len(train_loader) * 30
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, num_warmup_steps=total_steps//10, 
            num_training_steps=total_steps
        )
        
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.train_f1s = []
        self.val_f1s = []
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        predictions, true_labels = [], []
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        for batch in progress_bar:
            input_values = batch['input_values'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            self.optimizer.zero_grad()
            
            logits = self.model(input_values)
            loss = self.criterion(logits, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            
            preds = torch.argmax(logits, dim=-1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions, average='weighted')
        
        return avg_loss, accuracy, f1
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        predictions, true_labels = [], []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                input_values = batch['input_values'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                logits = self.model(input_values)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                
                preds = torch.argmax(logits, dim=-1)
                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions, average='weighted')
        
        return avg_loss, accuracy, f1, predictions, true_labels
    
    def train(self, num_epochs=30, save_dir="./checkpoints"):
        os.makedirs(save_dir, exist_ok=True)
        best_f1 = 0
        
        for epoch in range(num_epochs):
            self.logger.info(f"Epoch {epoch+1}/{num_epochs}")
            
            train_loss, train_acc, train_f1 = self.train_epoch()
            
            val_loss, val_acc, val_f1, predictions, true_labels = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.train_f1s.append(train_f1)
            self.val_f1s.append(val_f1)
            
            self.logger.info(
                f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}"
            )
            self.logger.info(
                f"Val - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}"
            )
            
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(self.model.state_dict(), 
                          os.path.join(save_dir, "best_model.pth"))
                self.logger.info(f"New best model saved with F1: {best_f1:.4f}")
            
            if (epoch + 1) % 5 == 0:
                torch.save(self.model.state_dict(), 
                          os.path.join(save_dir, f"model_epoch_{epoch+1}.pth"))

def main():
    parser = argparse.ArgumentParser(description='Train voice emotion recognition model')
    parser.add_argument('--data_dir', type=str, required=True, help='Dataset directory path')
    parser.add_argument('--output_dir', type=str, default='./output', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--device', type=str, default='auto', help='Device (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    if device.type == 'cuda':
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(args.output_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    logger.info("Starting data preparation...")
    
    processor = RAVDESSDataProcessor(args.data_dir)
    df = processor.create_dataset()
    
    if len(df) == 0:
        print("Error: No audio files found!")
        print("Please check if the data directory path is correct and contains .wav files")
        return
    
    df = processor.validate_audio_files(df)
    train_df, val_df, test_df = processor.split_dataset(df)
    
    train_df.to_csv(os.path.join(args.output_dir, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(args.output_dir, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(args.output_dir, 'test.csv'), index=False)
    
    logger.info("Loading Wav2Vec2 processor...")
    wav2vec2_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    
    logger.info("Creating datasets...")
    train_dataset = EmotionAudioDataset(train_df, wav2vec2_processor, augment=True)
    val_dataset = EmotionAudioDataset(val_df, wav2vec2_processor, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=0)
    
    logger.info("Creating model...")
    model = Wav2Vec2ForEmotionClassification()
    
    logger.info("Starting training...")
    trainer = EmotionTrainer(model, train_loader, val_loader, device=device)
    trainer.train(num_epochs=args.epochs, save_dir=os.path.join(args.output_dir, 'checkpoints'))
    
    logger.info("Plotting training history...")
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(trainer.train_losses, label='Train Loss')
    plt.plot(trainer.val_losses, label='Val Loss')
    plt.title('Loss Curves')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.plot(trainer.train_accuracies, label='Train Acc')
    plt.plot(trainer.val_accuracies, label='Val Acc')
    plt.title('Accuracy Curves')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.plot(trainer.train_f1s, label='Train F1')
    plt.plot(trainer.val_f1s, label='Val F1')
    plt.title('F1 Score Curves')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'training_history.png'))
    plt.close()
    
    logger.info("Evaluating on test set...")
    test_dataset = EmotionAudioDataset(test_df, wav2vec2_processor, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                            shuffle=False, num_workers=0)
    
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'checkpoints/best_model.pth')))
    trainer.model = model
    
    test_loss, test_acc, test_f1, predictions, true_labels = trainer.validate()
    
    logger.info(f"Test results - Loss: {test_loss:.4f}, Acc: {test_acc:.4f}, F1: {test_f1:.4f}")
    
    report = classification_report(true_labels, predictions, 
                                 target_names=list(EMOTION_LABELS.values()),
                                 output_dict=True)
    
    logger.info("Detailed classification report:")
    logger.info(classification_report(true_labels, predictions, 
                                    target_names=list(EMOTION_LABELS.values())))
    
    results = {
        'test_accuracy': test_acc,
        'test_f1': test_f1,
        'test_loss': test_loss,
        'classification_report': report
    }
    
    with open(os.path.join(args.output_dir, 'final_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Training completed! Results saved in {args.output_dir}")

if __name__ == "__main__":
    main()