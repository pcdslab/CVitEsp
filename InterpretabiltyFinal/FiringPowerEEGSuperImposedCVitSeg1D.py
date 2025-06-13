import numpy as np
import torch
import torch.nn as nn
import os
from transformers import (
    AutoModelForImageClassification
)
import matplotlib.pyplot as plt
import matplotlib as mpl
from safetensors.torch import load_file
import os
import re
from pathlib import Path
mpl.rcParams['agg.path.chunksize'] = 10000

sampling_rate    = 256                                      # Hz; change if different
segment_secs     = 5
window_size      = 29                                       # in segments

# Derived
seg_len          = segment_secs * sampling_rate            # samples per segment
#model_paths      = [models_dir + fn for fn in model_filenames]

# each inner list contain [BM, Run]
AllBMRun = [["01","2"],["02","1"],["03","0"],["04","1"],["05","1"],["06","0"],["07","2"],["08","0"],["09","2"],["10","2"],["11","0"],["12","0"]] 

# huggingface access token
access_token = "huggingface access token"
model_checkpoint = "nvidia/mit-b0"
label2id = {0:0,1:1}
id2label = {0:0,1:1}

#base path for EEG and Metadata files
eeg_dir = '/InterpretabiltyFinal/Data/montage/'
met_path = '/InterpretabiltyFinal/Data/meta_data/'

# grapg risk lables
risk_labels = {
        1/3: ' - Low risk',
        1/2: ' - Medium risk',
        2/3: ' - High risk'
    }
def already_processed(session_id):
    output_dir = f'/InterpretabiltyFinal/figures/CSeg1d/'
    bm01 = os.path.join(output_dir,f"{session_id}_BM01.jpeg")
    allbms = os.path.join(output_dir, f"{session_id}_all_BMs.jpeg")
    return  os.path.exists(bm01) and os.path.exists(allbms)


class customCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv1d(in_channels=20,out_channels=64,kernel_size=3,padding=1,stride=1), #shape (B,64,1280)
            nn.BatchNorm1d(64),

            nn.Conv1d(in_channels=64,out_channels=128,kernel_size=3,padding=1,stride=1), #shape (B,128,1280)
            nn.BatchNorm1d(128),

            nn.MaxPool1d(kernel_size=2),  #shape (B,128,640)
            nn.ReLU(),

            nn.Conv1d(in_channels = 128, out_channels=256, kernel_size=3, padding=1, stride=1), #shape(B,256,640)
            nn.BatchNorm1d(256),

            nn.Conv1d(in_channels = 256, out_channels=320, kernel_size=3, padding=1, stride=1), #shape(B,256,640)
            nn.BatchNorm1d(320),

            nn.MaxPool1d(kernel_size=2) , #shape (B,320,320)
            nn.ReLU(),
            nn.BatchNorm1d(320)
            
        )
    def forward(self,x):
        print(x.shape)
        
        # x = x.squeeze(2)
        # print(x.shape)
  
        x = self.model(x)
        # print(x.shape)
        
    
        x = x.unsqueeze(1)
       
        x = x.repeat(1,3,1,1)

        return x
    
def all_Cseg_models(BMRun):

    models_dir_list = []
    base_dir = 'CviTModelsTraining/1D/ModelCheckpoint/Seg'

    for bm, run in BMRun:
        file_path = f"CNN_Segformer_BM{bm}_only_LN3_lr_1e3_run_{run}/model.safetensors"
        models_dir_list.append(os.path.join(base_dir,file_path))

    return models_dir_list



def getSessionNames():
    SessionNames = []
    eeg_dir_path = Path(eeg_dir)
    for file in eeg_dir_path.iterdir():
        if file.is_file():
            SessionNames.append(file.stem)
    return SessionNames
            # print(file.stem)

def getDataFiles():
    paths = []
    ALLSession = getSessionNames()
    for sessionID in ALLSession:
        eegpath  = f'/InterpretabiltyFinal/Data/montage/{sessionID}.npy'       
        metpath  = f'/InterpretabiltyFinal/Data/meta_data/{sessionID}.txt'
        paths.append([eegpath,metpath,sessionID])
    return paths

def parse_metadata(metadata_path):
    """
    Parse a metadata .txt file for cumulative seizure start/end times.

    Each File block:
      File Name: …
      File Start Time: <start_s>
      File End Time:   <end_s>
      Number of Seizures in File: <n>
      [ Seizure Start Time: <s> seconds
        Seizure End Time:   <e> seconds ] * n

    This will return absolute times (in seconds) across all files.

    Parameters:
    - metadata_path (str): path to the .txt metadata file.

    Returns:
    - List of (start_s, end_s) tuples for all seizures (absolute time).
    """
    seizure_times   = []
    cumulative_off  = 0.0
    prev_file_dur   = None
    start_pattern   = re.compile(r'File Start Time:\s*([\d.]+)')
    end_pattern     = re.compile(r'File End Time:\s*([\d.]+)')
    s_start_pattern = re.compile(r'Seizure Start Time:\s*([\d.]+)')
    s_end_pattern   = re.compile(r'Seizure End Time:\s*([\d.]+)')

    with open(metadata_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('File Name:'):
                # when a new file starts, accumulate the previous file's duration
                if prev_file_dur is not None:
                    cumulative_off += prev_file_dur
                prev_file_dur = None

            m = start_pattern.match(line)
            if m:
                file_start = float(m.group(1))
                continue

            m = end_pattern.match(line)
            if m:
                file_end = float(m.group(1))
                # duration = end - start (handles non-zero starts too)
                prev_file_dur = file_end - file_start
                continue

            m = s_start_pattern.match(line)
            if m:
                rel_s = float(m.group(1))
                abs_s = cumulative_off + rel_s
                seizure_times.append([abs_s, None])
                continue

            m = s_end_pattern.match(line)
            if m and seizure_times:
                rel_e = float(m.group(1))
                abs_e = cumulative_off + rel_e
                seizure_times[-1][1] = abs_e
                continue

    # filter out incomplete entries
    return [(s, e) for s, e in seizure_times if s is not None and e is not None]


def LoadEEGData(eeg_path):
    raw = np.load(eeg_path)  # maybe shape (20, n_samples) or (n_samples, 20)
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D array from {eeg_path}, got shape {raw.shape}")

    expected_n_channels = 20
    # detect & transpose if needed
    if raw.shape[0] == expected_n_channels and raw.shape[1] > expected_n_channels:
        # raw is (channels, samples) → transpose to (samples, channels)
        eeg = raw.T
        print(f"Transposed EEG from {raw.shape} to {eeg.shape} (samples, channels).")
    elif raw.shape[1] == expected_n_channels and raw.shape[0] > expected_n_channels:
        # raw is already (samples, channels)
        eeg = raw
        print(f"Loaded EEG with shape {eeg.shape} (samples, channels).")
    else:
        raise ValueError(
            f"Cannot infer orientation: raw shape {raw.shape}, expecting one axis == {expected_n_channels}"
        )

    n_samples, n_channels = eeg.shape
    # times = np.arange(n_samples) / sampling_rate

    print(f"Final EEG: {n_samples} samples × {n_channels} channels")

    # 1. Segment the EEG into non‐overlapping 5 s windows
    n_segments = n_samples // seg_len
    if n_segments <= 0:
        raise ValueError(
            f"EEG too short ({n_samples} samples) for at least one {segment_secs}s segment ({seg_len} samples)."
        )

    # segments shape: (n_segments, seg_len, n_channels)
    segments = np.stack(
        [eeg[i*seg_len:(i+1)*seg_len, :] for i in range(n_segments)],
        axis=0
    ).astype(np.float32)

    print(f"Segments array shape: {segments.shape}  (n_segments, seg_len, n_channels)")

    # 2. Use segments directly as model input (batch, time, channels)
    # print(X)
    X = torch.from_numpy(segments).to("cuda")
    X = X*(10**6)
    return X, n_segments, eeg

def LoadModel(ModelPathList):
    models = []
    for model_path in ModelPathList:
        
        print(f'Loading {model_path}…')
        model = AutoModelForImageClassification.from_pretrained(model_checkpoint,
                label2id=label2id,
                id2label=id2label,
                ignore_mismatched_sizes = True,
                token=access_token)
        custom_CNN_layer = customCNN()
        first_patch_embed=model.segformer.encoder.patch_embeddings[0]
        model.segformer.encoder.patch_embeddings[0] = nn.Sequential(custom_CNN_layer,first_patch_embed)
        model.to("cuda")
        state_dict = load_file(model_path)
        # print(state_dict["segformer.encoder.patch_embeddings[0].model"])
        # print("here")
        model.load_state_dict(state_dict)
        # model.eval()
        models.append(model)
    return models

def GetModelsPrediction(models,data,n_Segaments):
    

    probs = np.zeros((len(models), n_Segaments), dtype=np.float32)
    batch_size = 32


    for i, model in enumerate(models):
        # prob = []
        print(f"\n→ Model {i+1}/{len(models)}")
        
        # Set model to evaluation mode
        model.eval()
        
        # Forward pass without gradient computation
        with torch.no_grad():
            try:
                for batch_start in range(0, data.size(0), batch_size):
                    batch_end = batch_start + batch_size
                    batch_data = data[batch_start:batch_end].to("cuda")
                    
                    # Forward pass
                    output = model(batch_data.permute(0, 2, 1))
                    batch_probs = torch.softmax(output.logits, dim=-1)[:, 1]
                    
                    # Store results and free batch memory
                    probs[i, batch_start:batch_end] = batch_probs.cpu().numpy()
                    del batch_data, output, batch_probs

            except RuntimeError as e:
                raise ValueError(f"Input shape mismatch in Model {i+1}: {str(e)}")

            # if len(prob) == 0:
            #     raise ValueError(f"Model {i+1} returned empty predictions. Check input dimensions.")
                
            # Flatten and store predictions
            # probs[i, :] = prob
    return probs

    # print(f'✅ Loaded {len(models)} models: {ModelPathList}')
    # return models

def GetFiringPowerBin(probs, NumberOFModels):
    window_size = 5

    # --- Original (continuous) firing‐power ---
    # firing_power_cont has shape (n_models, n_segments)
    firing_power_cont = np.array([
        np.convolve(probs[i],
                    np.ones(window_size)/window_size,
                    mode='same')
        for i in range(NumberOFModels)
    ])

    # --- Binarize probabilities then compute firing‐power ---
    threshold = 0.5
    # binarized shape: (n_models, n_segments), values 0 or 1
    binarized = (probs >= threshold).astype(np.float32)

    # firing_power_bin has shape (n_models, n_segments)
    firing_power_bin = np.array([
        np.convolve(binarized[i],
                    np.ones(window_size)/window_size,
                    mode='same')
        for i in range(NumberOFModels)
    ])

    return firing_power_bin

def GetSingleBMGraph(raw_eeg,probs,firing_power_bin,seizure_times, session_id,model_idx=0):
    # model_idx = 0

    # 1) Convert EEG to microvolts
    eeg_uV = raw_eeg * 1e6  # now in µV

    # 2) Derive dimensions
    n_samples, n_channels = eeg_uV.shape
    _, n_segments = probs.shape

    # 3) Compute vertical offset for channel stacking
    p2p = np.max(eeg_uV) - np.min(eeg_uV)
    offset = p2p * 1.2e-2

    # 4) Time axes
    times = np.arange(n_samples) / sampling_rate
    seg_times = np.arange(n_segments) * segment_secs + (segment_secs / 2)

    # 5) Create figure and dual axes
    fig, ax = plt.subplots(figsize=(15, 8))
    ax2 = ax.twinx()

    # 6) Plot stacked EEG on left axis
    for ch in range(n_channels):
        if ch == n_channels-1:
            ax.plot(times, eeg_uV[:, ch] + ch * offset, color='grey', linewidth=0.5, alpha=0.4, label='EEG Data')
        else:
            ax.plot(times, eeg_uV[:, ch] + ch * offset, color='grey', linewidth=0.5, alpha=0.4)

    # 7) Highlight seizure periods
    for start, end in seizure_times:
        ax.axvspan(start, end, color='red', alpha=0.3)

    # 8) Plot predictions on right axis
    ax2.plot(seg_times, probs[model_idx], color="#0000FF", label='Probability')
    #ax2.plot(seg_times, firing_power_cont[model_idx], color='cyan', label='Cont. FP')
    ax2.plot(seg_times, firing_power_bin[model_idx], color='red', linestyle='-.', label='Firing Power')

    # 9) Add small 'x' markers + in-plot risk labels on the right axis
    
    # x‐position for markers (a few seconds before your x‐axis max)
    x_marker = times[-1] - segment_secs

    for thr, col in [(1/3, 'green'), (1/2, 'orange'), (2/3, 'brown')]:
        # plot the x marker
        ax2.plot(
            x_marker, thr,
            color=col,
            linestyle='',
            marker='.',
            markersize=12,
            markeredgewidth=3#,
            #label=f'{thr:.2f} threshold'  # for your legend
        )
        # add the label text to the left of the marker
        ax2.text(
            x_marker + segment_secs,  # shift left
            thr,
            risk_labels[thr],
            color=col,
            va='center',
            ha='left',                   # right‐align text at its x‐position
            fontsize='large'
        )

    # 10) Axis limits
    ax.set_ylim(-0.5 * offset, (n_channels - 0.5) * offset)
    ax2.set_ylim(0, 1.01)

    # 11) Labels, title, legend
    ax.set_xlabel('Time (s)', fontsize='large')
    ax.set_ylabel('EEG (microvolts)', fontsize='large', loc = 'bottom')
    ax2.set_ylabel('Probability / Firing Power', fontsize='large', loc = 'bottom')
    ax.set_yticks([])

    ax.set_xlim([0, times[-1]])

    ax.set_title(f'Subject `{session_id}` EEG overlayed on prediction from BM{model_idx+1:02d}', fontsize='large')
    #handles, labels = ax2.get_legend_handles_labels()
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax2.legend(handles, labels, loc='upper right', ncol=1, fontsize='large')

    plt.tight_layout()
    directory = f'/InterpretabiltyFinal/figures/CSeg1d'
    os.makedirs(directory, exist_ok=True)

    plt.savefig(os.path.join(directory,f'{session_id}_BM{model_idx+1:02d}.jpeg'), format='jpeg', dpi=300)
    plt.close()
    # plt.show()

def GetALLBMGraph(raw_eeg,probs,firing_power_bin,seizure_times, session_id):
    eeg_uV  = raw_eeg * 1e6                         # convert EEG to µV
    n_samples, n_channels = eeg_uV.shape
    n_models, n_segments   = probs.shape

    p2p = np.max(eeg_uV) - np.min(eeg_uV)             # peak-to-peak (µV)
    offset = p2p * 1.2e-2                                   # vertical stack spacing

    times = np.arange(n_samples) / sampling_rate       # time in seconds
    seg_times = np.arange(n_segments) * segment_secs + (segment_secs/2)

    x_marker = times[-1] - segment_secs

    # 2) Set up 4×3 subplots
    fig, axes = plt.subplots(4, 3, figsize=(18, 16), sharex=True)
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        if i >= n_models:
            fig.delaxes(ax)
            continue

        ax2 = ax.twinx()
        # — stacked EEG on left axis —
        for ch in range(n_channels):
            if ch == n_channels-1:
                ax.plot(times, eeg_uV[:, ch] + ch * offset, color='grey', linewidth=0.5, alpha=0.4, label='EEG Data')
            else:
                ax.plot(times, eeg_uV[:, ch] + ch * offset, color='grey', linewidth=0.5, alpha=0.4)
        # — shade seizures —
        for start, end in seizure_times:
            ax.axvspan(start, end, color='red', alpha=0.2)

        # — predictions on right axis —
        ax2.plot(seg_times, probs[i],              color='blue',   label='Probability')
        #ax2.plot(seg_times, firing_power_cont[i],  color='cyan',   label='Cont FP')
        ax2.plot(seg_times, firing_power_bin[i],   color='red', linestyle='--', label='Firing Power')

        # — threshold lines on right axis —
        for thr, col in [(1/3, 'green'), (1/2, 'orange'), (2/3, 'brown')]:
            # plot the x marker
            ax2.plot(
                x_marker, thr,
                color=col,
                linestyle='',
                marker='.',
                markersize=12,
                markeredgewidth=3#,
                #label=f'{thr:.2f} threshold'  # for your legend
            )
            # add the label text to the left of the marker
            ax2.text(
                x_marker - segment_secs,  # shift left
                thr,
                risk_labels[thr][3:-5] + ' - ',
                color=col,
                va='center',
                ha='right',                   # right‐align text at its x‐position
                fontsize='large'
            )

        # — axis limits —
        ax.set_ylim(-0.5*offset, (n_channels - 0.5)*offset)
        ax2.set_ylim(0, 1)

        # — clean up & labels —
        ax.set_yticks([])           # hide EEG y-ticks
        if i % 3 == 0:
            ax.set_ylabel('EEG (microvolts)', fontsize='large')
        if i // 3 == 3:
            ax.set_xlabel('Time (s)', fontsize='large')
        if i % 3 == 2:
            ax2.set_ylabel('Prob / FP', fontsize='large')

        ax.set_title(f'Subject `{session_id}` BM{i+1:02d}', fontsize='large')
        ax.set_xlim([0, times[-1]])
        
    # 3) Global legend for predictions & thresholds
    #handles, labels = ax2.get_legend_handles_labels()
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize='large')


    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    directory = f'/InterpretabiltyFinal/figures/CSeg1d'
    os.makedirs(directory, exist_ok=True)

    plt.savefig(os.path.join(directory,f'{session_id}_all_BMs.jpeg'), format='jpeg', dpi=300)
    # plt.show()
    plt.close()


if __name__ == '__main__':
    AlldataPaths = getDataFiles()
    ALLModelsPath = all_Cseg_models(AllBMRun)  
    num_of_models = len(ALLModelsPath)

    AllModels=LoadModel(ALLModelsPath)

    for eeg_path,met_path,session_ID in AlldataPaths:
        if already_processed(session_ID):
            print(f"Skipping {session_ID}: already processed.")
            continue

        # parse metadat to get seizure times
        seizure_times = parse_metadata(met_path) 

        # process raw eeg data, return processed, data, number of segments, and raweeg
        data, n_segments, eeg = LoadEEGData(eeg_path) 

        # get probality for each model for this session
        ALLprobs = GetModelsPrediction(AllModels,data,n_segments) 

        # get binary firing power bin
        firing_power_bin = GetFiringPowerBin(ALLprobs,num_of_models) 

        # Create single BM graph (default to BM 01)
        GetSingleBMGraph(eeg,ALLprobs,firing_power_bin,seizure_times, session_ID,model_idx=0)

        #Create all BM graph
        GetALLBMGraph(eeg,ALLprobs,firing_power_bin,seizure_times, session_ID)

        del data






# session_id = "vld_tgc_s002_ar1"
# eeg_path         = f'/disk/raptor-array/SaeedLab-Data/EEG/epilepsy/git_test_v00_mlspredb_script/montage/{session_id}.npy'       
# met_path         = f'/disk/raptor-array/SaeedLab-Data/EEG/epilepsy/git_test_v00_mlspredb_script/meta_data/{session_id}.txt'