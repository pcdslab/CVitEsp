import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import h5py
import os
from transformers import (
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, auc
from torch.utils.data import Dataset, DataLoader
import wandb

os.environ["WANDB_API_KEY"] = "WandB API key"
os.environ["WANDB_PROJECT"] = "Project Name"  # name your W&B project
os.environ["WANDB_LOG_MODEL"] = "false"

access_token = "HuggingFace Access Token"


def collate_fn(batch):
    # inputs, labels = batch
    return {
        'pixel_values': torch.stack([x[0] for x in batch]),
        'labels': torch.tensor([y[1] for y in batch])
    }

def compute_metrics(eval_preds):
    
    logits, labels = eval_preds
    print(f"logits : {logits} , labels {labels} ")
    predictions = np.argmax(logits,axis=1)
    print(f"predictions : {predictions}")
    # score = accuracy.compute(predictions=predictions, references=labels)
    # preds = torch.argmax(logits, dim=-1)
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].cpu().numpy()
    cm = confusion_matrix(labels, predictions)

    TN, FP, FN, TP = cm.ravel()
    acc = (TP+TN)/(TP+FP+FN+TN)
    # print(f"Accuracy: {acc}, {score}")

    sensitivity = TP / (TP + FN)
    # print(f"c (Recall): {sensitivity}")

    Specificity = TN / (TN + FP)
    # print(f"Specificity : {Specificity}")

    roc_auc = roc_auc_score(labels, probs)
    # print(f"ROC AUC Score: {roc_auc}")
    
    # predictions.extend(preds.cpu().numpy())
    # true_labels = logits_true_lables[1]
    # pred_scores = softmax(logits, axis=1)
    # results = roc_auc_score.compute(references=labels, prediction_scores=pred_scores)
    # print(f"ROC AUC Score {result}")
    # print(f"Accuracy {score}")
    eval_dic = {"accuracy":acc,"Sensitivity":sensitivity,"Specificity":Specificity,"ROC AUC Score":roc_auc}
    # auc = metric_auc.compute(prediction_scores=pred_scores, references=labels)['roc_auc']
    # return {"roc_auc": auc}
    return eval_dic

class TimeSeriesDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __shape__(self):
        return self.data.shape()

    def __getitem__(self, idx):
        data_point = self.data[idx]
        data_point = data_point*(10**6)
        data_point = np.expand_dims(data_point, axis=1)
        data_point = data_point.transpose(2,1,0)
        # if self.transform:
            # Convert to PIL image and then apply tensor transformation
        # three_channel_data_point = np.stack([data_point*(10**6)] * 3, axis=0)
        return torch.tensor(data_point, dtype=torch.float32), torch.tensor(self.labels[idx],dtype=torch.long)
    
class customCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels=20,out_channels=64,kernel_size=(3,1),padding=1,stride=1), #shape (B,64,1,1280)
            nn.BatchNorm2d(64),

            nn.Conv2d(in_channels=64,out_channels=128,kernel_size=(3,1),padding=1,stride=1), #shape (B,128,1,1280)
            nn.BatchNorm2d(128),

            nn.MaxPool2d(kernel_size=(1,2)),  #shape (B,128,1,640)
            nn.ReLU(),

            nn.Conv2d(in_channels = 128, out_channels=256, kernel_size=(3,1), padding=1, stride=1), #shape(B,256,1,640)
            nn.BatchNorm2d(256),

            nn.Conv2d(in_channels = 256, out_channels=320, kernel_size=(3,1), padding=1, stride=1), #shape(B,256,1,640)
            nn.BatchNorm2d(320),

            nn.MaxPool2d(kernel_size=(1,2)) , #shape (B,320,1,320)
            nn.ReLU(),
            nn.BatchNorm2d(320)
            
        )
    def forward(self,x):
        # print(x.shape)
        x = self.model(x)
        x = x.squeeze(2)
        x = x.unsqueeze(1)
        x = x.repeat(1,3,1,1)
        # x = x.permute(0,1,3,2) # check if it makes difference
        return x
    
label2id = {0:0,1:1}
id2label = {0:0,1:1}

bm_list = [["01","02","01"], ["02","02","02"],["03","02","05"],["04","05","01"],["05","05","02"],["06","05","05"],["07","15","01"],["08","15","02"],["09","15","05"],["10","30","01"],["11","30","02"],["12","30","05"]]
base_path = "Data"
for bm in bm_list:
    benc_mark=bm[0]
    train_path = f"tuhszr_sngfld_unscld_unfilt_blcrnd_srate256Hz_bmrk{bm[0]}_sph{bm[1]}m_sop{bm[2]}m_seg05s_ovr00s_fold00_tuhstd_train_values.hdf5"
    train_labs = f"tuhszr_sngfld_unscld_unfilt_blcrnd_srate256Hz_bmrk{bm[0]}_sph{bm[1]}m_sop{bm[2]}m_seg05s_ovr00s_fold00_tuhstd_train_labels.csv"
    valid_path = f"tuhszr_sngfld_unscld_unfilt_blcrnd_srate256Hz_bmrk{bm[0]}_sph{bm[1]}m_sop{bm[2]}m_seg05s_ovr00s_fold00_tuhstd_valid_values.hdf5"
    valid_labs = f"tuhszr_sngfld_unscld_unfilt_blcrnd_srate256Hz_bmrk{bm[0]}_sph{bm[1]}m_sop{bm[2]}m_seg05s_ovr00s_fold00_tuhstd_valid_labels.csv"

    print('Reading data to verify correct writes ...')
    X_train_read_hdf = h5py.File(os.path.join(base_path,train_path),'r')
    X_train_read = X_train_read_hdf['tracings'][:]
    print('Training values array shape:', X_train_read.shape)
    #X_train_read_hdf.close()

    y_train_read_csv = pd.read_csv(os.path.join(base_path,train_labs), header=None, index_col = None)
    y_train_read = y_train_read_csv.values.squeeze()
    print('Training labels array shape:', y_train_read.shape)       

    X_valid_read_hdf = h5py.File(os.path.join(base_path,valid_path),'r')
    X_valid_read = X_valid_read_hdf['tracings'][:]     
    print('Validate values array shape:', X_valid_read.shape)
    #X_valid_read_hdf.close()  

    y_valid_read_csv = pd.read_csv(os.path.join(base_path,valid_labs), header=None, index_col = None)
    y_valid_read = y_valid_read_csv.values.squeeze()
    print('Training labels array shape:', y_valid_read.shape)

    print('Verification Complete!')

    train_dataset = TimeSeriesDataset(X_train_read, y_train_read)
    val_dataset = TimeSeriesDataset(X_valid_read, y_valid_read)

    for count in range(3):

    
        model_checkpoint = "nvidia/mit-b0"
        model = AutoModelForImageClassification.from_pretrained(
            model_checkpoint,
            label2id=label2id,
            id2label=id2label,
            ignore_mismatched_sizes = True,
            token=access_token,# provide this in case you're planning to fine-tune an already fine-tuned checkpoint
        )
        custom_CNN_layer = customCNN()
        first_patch_embed=model.segformer.encoder.patch_embeddings[0]
        model.segformer.encoder.patch_embeddings[0] = nn.Sequential(custom_CNN_layer,first_patch_embed)
        model.to("cuda")

        for name, param in model.named_parameters():
            if (f"segformer.encoder.patch_embeddings.{0}" in name) or (f"segformer.encoder.layer_norm.3" in name) or ("classifier" in name):
                param.requires_grad = True
                print(name)
            else:
                param.requires_grad = False

        num_params = sum([model_p.numel() for model_p in model.parameters()])
        trainable_params = sum([model_p.numel() for model_p in model.parameters() if model_p.requires_grad])

        print(f"{num_params = :,} | {trainable_params = :,}")

        # if benc_mark in ("10","12"):
        #     batch_size = 32
        # else:
        batch_size = 128
    # model_name = model_checkpoint.split("/")[-1]
        output_dir = f"/CviTModelsTraining/2D/ModelCheckpoint/Seg/CNN_Segformer_BM{benc_mark}_only_LN3_lr_1e3_run_{count}"
        training_args = TrainingArguments(
            output_dir=output_dir,
            run_name=f"CNN2D_Segformer_BM{benc_mark}_only_LN3_run_{count}",
            remove_unused_columns=False,
            evaluation_strategy = "epoch",
            save_strategy = "epoch",
            learning_rate=1e-3,
            per_device_train_batch_size=batch_size,
            # gradient_accumulation_steps=4,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=10,
            warmup_ratio=0.1,
            weight_decay=0.01,
            logging_strategy='epoch',
            load_best_model_at_end=True,
            save_total_limit=1,
            metric_for_best_model="accuracy",
            push_to_hub=False,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=collate_fn,
            compute_metrics=compute_metrics,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            # tokenizer = processor,
        )

        trainer.train()
        trainer.save_model(output_dir)

        logits_true_lables=trainer.predict(val_dataset)
        wandb.finish()
        predictions, probs = [], []
        logits=torch.tensor(logits_true_lables[0])
        preds = torch.argmax(logits, dim=-1)
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        predictions.extend(preds.cpu().numpy())
        true_labels = logits_true_lables[1]

        cm = confusion_matrix(true_labels, predictions)
        TN, FP, FN, TP = cm.ravel()
        acc = (TP+TN)/(TP+FP+FN+TN)
        print(f"Accuracy: {acc}")
        sensitivity = TP / (TP + FN)
        print(f"Sensitivity (Recall): {sensitivity}")
        Specificity = TN / (TN + FP)
        print(f"Specificity : {Specificity}")
        roc_auc = roc_auc_score(true_labels, probs)
        print(f"ROC AUC Score: {roc_auc}")

        checkpoint = trainer.state.best_model_checkpoint
        print(f"checkpoint: {checkpoint}")

        data = {
            "Bench_Mark" : [bm[0]],
            "Model":["CNN_Segformer"],
            "Stages":["CNN_embed_ln_class"],
            "run":[count],
            "Accuracy" : [acc],
            "Sensitivity" : [sensitivity],
            "Specificity": [Specificity],
            "ROC AUC Score": [roc_auc],
            "Checkpoint": [checkpoint]
            
        }



        file_name = "CNN2D_segformer_ALLBM.csv"
        df = pd.DataFrame(data)

        # Check if file exists
        if os.path.isfile(file_name):
            # Append to the existing file without headers
            df.to_csv(file_name, mode='a', index=False, header=False)
        else:
            # Write a new file with headers
            df.to_csv(file_name, index=False)
        print(f"{file_name} created and data written(or appended if file exists)")

        np.savetxt(f'/CviTModelsTraining/2D/ResultsCSV/Seg/Probablity_{output_dir.split("/")[-1]}.csv', probs, delimiter=',', fmt='%f')
        np.savetxt(f'/CviTModelsTraining/2D/ResultsCSV/Seg/True_labels_{output_dir.split("/")[-1]}.csv', true_labels, delimiter=',', fmt='%d')

    data = {
        "Bench_Mark" : [""],
        "Model":[""],
        "Stages":[""],
        "Run":[""],
        "Accuracy" : [""],
        "Sensitivity" : [""],
        "Specificity": [""],
        "ROC AUC Score": [""],
        "Checkpoint": [""]
        
    }



    file_name = "CNN2D_segformer_ALLBM.csv"
    df = pd.DataFrame(data)

    # Check if file exists
    if os.path.isfile(file_name):
        # Append to the existing file without headers
        df.to_csv(file_name, mode='a', index=False, header=False)
    else:
        # Write a new file with headers
        df.to_csv(file_name, index=False)
    print(f"{file_name} created and data written(or appended if file exists)")
