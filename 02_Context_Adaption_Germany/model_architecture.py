import torch
import torch.nn as nn
from transformers import DistilBertPreTrainedModel, DistilBertModel
from torch.nn import BCEWithLogitsLoss

class DistilBertForMultitask(DistilBertPreTrainedModel):
    # The pos_weight_value is passed here from train_mtl.py
    def __init__(self, config, pos_weight_value=None): 
        super().__init__(config)
        self.distilbert = DistilBertModel(config)
        
        # HEAD A: General Hate (political/xenophobic focus)
        self.dropout_hate = nn.Dropout(0.1)
        self.classifier_hate = nn.Linear(config.hidden_size, 1) 
        
        # HEAD B: Misogyny (specific focus)
        self.dropout_misogyny = nn.Dropout(0.1)
        self.classifier_misogyny = nn.Linear(config.hidden_size, 1)
        
        if pos_weight_value is not None:
            self.register_buffer('pos_weight', torch.tensor([pos_weight_value]))
        else:
            self.pos_weight = None

        self.init_weights()

    # This function expects the combined 'labels' tensor from the HuggingFace Trainer
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        # Run base model
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        hidden_state = outputs[0][:, 0]  

        # Prediction Head A
        x_hate = self.dropout_hate(hidden_state)
        logits_hate = self.classifier_hate(x_hate).squeeze(-1)

        # Prediction Head B
        x_misogyny = self.dropout_misogyny(hidden_state)
        logits_misogyny = self.classifier_misogyny(x_misogyny).squeeze(-1)

        loss = None
        if labels is not None:
            # Splitting the combined [batch, 2] labels tensor internally
            labels_hate = labels[:, 0]
            labels_misogyny = labels[:, 1]

            # Loss A: General Hate (Standard BCE)
            loss_fct = BCEWithLogitsLoss()
            loss_hate = loss_fct(logits_hate, labels_hate.float())

            # Loss B: Misogyny (With Masking (-1.0) and Weighting)
            mask = (labels_misogyny != -1.0).float()
            
            # Weighted Loss
            if self.pos_weight is not None:
                loss_fct_misogyny = BCEWithLogitsLoss(pos_weight=self.pos_weight, reduction='none')
            else:
                loss_fct_misogyny = BCEWithLogitsLoss(reduction='none')
                
            loss_misogyny_raw = loss_fct_misogyny(logits_misogyny, labels_misogyny.float())
            
            # Masking is applied 
        
            loss_misogyny_masked = (loss_misogyny_raw * mask).sum() / (mask.sum() + 1e-9)

            # Total Loss
            loss = loss_hate + loss_misogyny_masked

        # Output Tuple 
        output = (logits_hate, logits_misogyny)
        return ((loss,) + output) if loss is not None else output