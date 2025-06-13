import numpy as np
import pandas as pd
import sys
import h5py
from matplotlib import pyplot as plt
import os
import csv
import torch
import torch.nn.functional as F
from sklearn import metrics
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import evaluate
from transformers import (
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
    
)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve, auc
import wandb
import os
os.environ["WANDB_API_KEY"] = "WandB Api key"
os.environ["WANDB_PROJECT"] = "Project Name"  # name your W&B project
os.environ["WANDB_LOG_MODEL"] = "false"

access_token = "HuggingFace Access Token"

accuracy = evaluate.load('accuracy')
label2id = {0:0,1:1}
id2label = {0:0,1:1}
model_checkpoint = "nvidia/mit-b0"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BM_list = [["01","02","01"],["02","02","02"],["03","02","05"],["04","05","01"],["05","05","02"],["06","05","05"]]  




def collate_fn(batch):
    # inputs, labels = batch
    return {
        'pixel_values': torch.stack([x[0] for x in batch]),
        'labels': torch.tensor([y[1] for y in batch])
    }

def compute_metrics(eval_preds):
    
    logits, labels = eval_preds
    # print(f"logits : {logits} , labels {labels} ")
    predictions = np.argmax(logits,axis=1)
    # print(f"predictions : {predictions}")
    score = accuracy.compute(predictions=predictions, references=labels)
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
    # # print(f"ROC AUC Score: {roc_auc}")
    
    # predictions.extend(preds.cpu().numpy())
    # true_labels = logits_true_lables[1]
    # pred_scores = softmax(logits, axis=1)
    # results = roc_auc_score.compute(references=labels, prediction_scores=pred_scores)
    # print(f"ROC AUC Score {result}")
    # print(f"Accuracy {score}")
    eval_dic = {"accuracy":score["accuracy"],"Sensitivity":sensitivity,"Specificity":Specificity,"ROC AUC Score":roc_auc}
    # auc = metric_auc.compute(prediction_scores=pred_scores, references=labels)['roc_auc']
    # return {"roc_auc": auc}
    return eval_dic


def transform_data_point(data_point):
    # Break down into 5 data points of size (256, 20)
    transformed_data_points=[]
    sub_data_points = []
    sub_data_points.append(data_point[:512])
    sub_data_points.append(data_point[512:1024])
    #sub_data_points = np.array_split(data_point, 5)
    # ind = np.random.randint(0, 5)
    # ind = 2
    # sub_data_point = sub_data_points[ind]
    for sub_data_point in sub_data_points:
        replicated_data_point = np.tile(sub_data_point, (1, 26))  # Replicate 13 times (20 * 26 = 520)
        sec_dim = 512
        replicated_data_point = replicated_data_point[:, :sec_dim]  # Take the first 512 columns to form (512, 512)
        # replicated_data_point = np.stack([replicated_data_point] * 3, axis=0)
        transformed_data_points.append(replicated_data_point)
        # print(f"Shape of data point is {replicated_data_point.shape}", end="\r")
    return transformed_data_points

def transform_dataset(data, labels):
    new_data = []
    new_labels = []
    for i in range(len(data)):
        transformed_data_points = transform_data_point(data[i].astype(np.float32))
        new_data.extend(transformed_data_points)
        new_labels.extend([labels[i]] * len(transformed_data_points))
    # return torch.stack(new_data),np.array(new_labels)
    return np.array(new_data), np.array(new_labels)



class TimeSeriesDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data_point = self.data[idx]
        # if self.transform:
            # Convert to PIL image and then apply tensor transformation
        three_channel_data_point = np.stack([data_point*(10**6)] * 3, axis=0)
        return torch.tensor(three_channel_data_point, dtype=torch.float32), torch.tensor(self.labels[idx],dtype=torch.long)

base_path  = "Data"

exp_list = [ # LR, Decay, Warumup, batch
    {"stages":[True,False,False,False,False,True,True],"Parms":[1.00E-03,0.81,0.623,128]},
    {"stages":[True,True,False,False,False,True,True],"Parms":[6.00E-04,0.85,0.759,64]},
    {"stages":[True,True,False,False,True,True,True],"Parms":[1.50E-05,0.535,0.3547,64]},
  ]


name_lis = ["embed", "st1", "st2", "st3", "st4", "LN", "cls"]

for bm in BM_list:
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

    transformed_train_data, transformed_train_labels = transform_dataset(X_train_read, y_train_read)
    transformed_val_data, transformed_val_labels = transform_dataset(X_valid_read, y_valid_read)
    # transformed_test_data, transformed_test_labels = transform_dataset(X_test_read, y_test_read)

    print(f"Transformed train data shape: {transformed_train_data.shape}")
    print(f"Transformed train labels shape: {transformed_train_labels.shape}")
    print(f"Transformed val data shape: {transformed_val_data.shape}")
    print(f"Transformed val labels shape: {transformed_val_labels.shape}")

    train_dataset = TimeSeriesDataset(transformed_train_data, transformed_train_labels)
    val_dataset = TimeSeriesDataset(transformed_val_data, transformed_val_labels)

    for exp in exp_list:

        if (bm[0] == "06") and (exp["stages"] == [True,False,False,False,False,True,True]):
            continue


        layers = exp["stages"]
        Parms = exp["Parms"]
        # if (bm[0]=="01") and (layers==[True,False,False,False,False,True,True]):
        #     continue

        for count in range(3):
            # global layers
            model = AutoModelForImageClassification.from_pretrained(
                    model_checkpoint,
                    label2id=label2id,
                    id2label=id2label,
                    ignore_mismatched_sizes = True,
                    token=access_token,
                ).to(device)
            for name, param in model.named_parameters():
                if (("segformer.encoder.patch_embeddings.0" in name) and (layers[0])) or ((("segformer.encoder.block.0" in name) or ("segformer.encoder.layer_norm.0" in name)) and (layers[1])) or ((("segformer.encoder.patch_embeddings.1" in name) or ("segformer.encoder.block.1" in name) or ("segformer.encoder.layer_norm.1" in name) ) and (layers[2])) or ((("segformer.encoder.patch_embeddings.2" in name) or ("segformer.encoder.block.2" in name) or ("segformer.encoder.layer_norm.2" in name)) and (layers[3])) or ((("segformer.encoder.patch_embeddings.3" in name) or ("segformer.encoder.block.3" in name)) and (layers[4])) or (("segformer.encoder.layer_norm.3" in name) and (layers[5])) or(("classifier" in name) and (layers[6])) :
                    # print(name)
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            
            
            

            # global nam
            nam=""
            for ind in range(len(layers)):
                if layers[ind]:
                    nam = nam + name_lis[ind] + "_"

            

            output_dir=f"SearchSpaceTraining/Seg/ModelCheckpoint/Mit_B0_BM{bm[0]}_{nam}_tune_params_run_{count}"
            
            training_args = TrainingArguments(
                    output_dir=output_dir,
                    report_to="wandb",  # enable logging to W&B
                    run_name=output_dir.split("/")[-1],
                    remove_unused_columns=False,
                    evaluation_strategy = "epoch",
                    save_strategy = "epoch",
                    learning_rate=Parms[0],
                    per_device_train_batch_size=Parms[3],
                    # gradient_accumulation_steps=4,
                    per_device_eval_batch_size=Parms[3],
                    num_train_epochs=10,
                    warmup_ratio=Parms[2],
                    weight_decay=Parms[1],
                    logging_steps=10,
                    load_best_model_at_end=True,
                    metric_for_best_model="accuracy",
                    push_to_hub=False,
                )
            
            #or("swinv2.encoder.layers.0" in name) or ("swinv2.encoder.layers.2" in name) or
            
            
            trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=collate_fn,
            compute_metrics=compute_metrics,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            # model_init=model_init,
            # data_collator=collate_fn,
            )
            # best_trial = trainer.hyperparameter_search(
            #      direction="minimize",
            #      backend="wandb",
            #      hp_space=wandb_hp_space,
            #      n_trials=10,
                
            #  )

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
                "Model":["MiT"],
                "Stages":[nam],
                "Run":[count],
                "Accuracy" : [acc],
                "Sensitivity" : [sensitivity],
                "Specificity": [Specificity],
                "ROC AUC Score": [roc_auc],
                "Checkpoint": [checkpoint]
                
            }



            file_name = "Mit_ALLBM_tuned_hp.csv"
            df = pd.DataFrame(data)

            # Check if file exists
            if os.path.isfile(file_name):
                # Append to the existing file without headers
                df.to_csv(file_name, mode='a', index=False, header=False)
            else:
                # Write a new file with headers
                df.to_csv(file_name, index=False)
            print(f"{file_name} created and data written(or appended if file exists)")

            np.savetxt(f'SearchSpaceTraining/Seg/ResultsCSV/Probablity_{output_dir.split("/")[-1]}.csv', probs, delimiter=',', fmt='%f')
            np.savetxt(f'SearchSpaceTraining/Seg/ResultsCSV/True_labels_{output_dir.split("/")[-1]}.csv', true_labels, delimiter=',', fmt='%d')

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



        file_name = "Mit_ALLBM_tuned_hp.csv"
        df = pd.DataFrame(data)

        # Check if file exists
        if os.path.isfile(file_name):
            # Append to the existing file without headers
            df.to_csv(file_name, mode='a', index=False, header=False)
        else:
            # Write a new file with headers
            df.to_csv(file_name, index=False)
        print(f"{file_name} created and data written(or appended if file exists)")
    
    data = {
            "Bench_Mark" : ["",""],
            "Model":["",""],
            "Stages":["",""],
            "Run":["",""],
            "Accuracy" : ["",""],
            "Sensitivity" : ["",""],
            "Specificity": ["",""],
            "ROC AUC Score": ["",""],
            "Checkpoint": ["",""]        
        }

    file_name = "Mit_ALLBM_tuned_hp.csv"
    df = pd.DataFrame(data)

    # Check if file exists
    if os.path.isfile(file_name):
        # Append to the existing file without headers
        df.to_csv(file_name, mode='a', index=False, header=False)
    else:
        # Write a new file with headers
        df.to_csv(file_name, index=False)
    print(f"{file_name} created and data written(or appended if file exists)")
            