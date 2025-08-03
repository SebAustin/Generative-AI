# Generative AI Fundamentals - LoRA Fine-Tuning

This project demonstrates lightweight fine-tuning of foundation models using LoRA (Low-Rank Adaptation) technique. The implementation focuses on adapting GPT-2 for sentiment analysis using the IMDB dataset.

## Project Overview

This project showcases parameter-efficient fine-tuning techniques that allow you to adapt large pre-trained models to specific tasks without requiring massive computational resources. The LoRA technique reduces the number of trainable parameters while maintaining model performance.

## Key Features

- **LoRA Implementation**: Uses Low-Rank Adaptation for efficient fine-tuning
- **GPT-2 Model**: Leverages the proven GPT-2 architecture for sequence classification
- **IMDB Dataset**: Uses the Stanford NLP IMDB dataset for sentiment analysis
- **Performance Comparison**: Evaluates model performance before and after fine-tuning
- **Parameter Efficiency**: Demonstrates how to fine-tune with minimal parameter updates

## Technical Details

### Model Architecture
- **Base Model**: GPT-2ForSequenceClassification
- **Fine-tuning Technique**: LoRA (Low-Rank Adaptation)
- **Dataset**: IMDB movie reviews (25,000 training samples, balanced classes)
- **Task**: Binary sentiment classification (positive/negative)

### Dataset Statistics
- Training samples: 25,000
- Test samples: 25,000
- Labels: 0 (negative), 1 (positive)
- Balanced distribution: 50% each class
- Text length: 52-13,704 characters

## Installation

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab
- CUDA-compatible GPU (recommended for faster training)

### Dependencies
```bash
pip install transformers
pip install datasets
pip install torch
pip install numpy
pip install pandas
pip install peft  # For LoRA implementation
```

## Usage

1. **Open the Jupyter Notebook**:
   ```bash
   jupyter notebook "Apply Lightweight Fine-Tuning to a Foundation Model.ipynb"
   ```

2. **Run the cells sequentially**:
   - Load and evaluate the pre-trained model
   - Prepare the IMDB dataset
   - Implement LoRA fine-tuning
   - Compare performance before and after fine-tuning

3. **Model Outputs**:
   - Fine-tuned model checkpoints are saved in the `lora_model_output/` directory
   - Training logs and evaluation metrics are provided

## Project Structure

```
1 Generative AI Fundamentals/
├── Apply Lightweight Fine-Tuning to a Foundation Model.ipynb
├── lora_model_output/
│   └── checkpoint-2084/
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── merges.txt
│       ├── optimizer.pt
│       ├── README.md
│       ├── rng_state.pth
│       ├── scheduler.pt
│       ├── special_tokens_map.json
│       ├── tokenizer_config.json
│       ├── tokenizer.json
│       ├── trainer_state.json
│       ├── training_args.bin
│       └── vocab.json
└── model_output/
```

## Key Learning Outcomes

1. **Understanding LoRA**: Learn how low-rank adaptation reduces computational costs
2. **Model Evaluation**: Compare pre-trained vs fine-tuned model performance
3. **Dataset Preparation**: Handle text classification datasets effectively
4. **Parameter Efficiency**: Understand trade-offs between model size and performance

## Performance Metrics

The project evaluates the model using:
- Accuracy on validation set
- Training and validation loss curves
- Confusion matrix for classification results

## Extensions

This project can be extended to:
- Other classification tasks (multi-class, multi-label)
- Different base models (BERT, RoBERTa, etc.)
- Other PEFT techniques (AdaLoRA, QLoRA)
- Custom datasets for domain-specific applications

## Troubleshooting

- **Memory Issues**: Reduce batch size or use gradient accumulation
- **CUDA Errors**: Ensure PyTorch is installed with CUDA support
- **Model Loading**: Check that all dependencies are correctly installed

## References

- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [PEFT Library](https://github.com/huggingface/peft)
- [IMDB Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) 