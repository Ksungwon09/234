import os
import pickle
import json
import streamlit as st
import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import subprocess
from models.model import GPTConfig, GPT
import time

os.environ["WANDB_MODE"] = "offline"

# Setup page config
st.set_page_config(page_title="Mini-TextRPG Scaling Law", layout="wide", page_icon="🤖")
st.title("🤖 Mini-TextRPG Scaling Law Dashboard")

# Model Loading Function (Cached)
@st.cache_resource
def load_model_and_meta(model_name):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    meta_path = os.path.join('data', 'textrpg', 'meta.pkl')
    if not os.path.exists(meta_path):
        return None, None, "meta.pkl not found."
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    ckpt_path = os.path.join('weights', f'{model_name}_ckpt.pt')
    if not os.path.exists(ckpt_path):
        return None, None, f"Checkpoint for {model_name} not found."
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    return model, meta, "Success"

def generate_text(model, meta, prompt, max_new_tokens, temperature, top_k):
    device = next(model.parameters()).device
    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi.get(c, 0) for c in s]
    decode = lambda l: ''.join([itos.get(i, '?') for i in l])
    start_ids = encode(prompt)
    x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])
    with torch.no_grad():
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
    return decode(y[0].tolist())

# --- Layout: 3 Tabs ---
tab1, tab2, tab3 = st.tabs(["📊 Scaling Law Dashboard", "🏋️‍♂️ Training Center", "🎮 TextRPG Playground"])

# --- TAB 1: Scaling Law Dashboard ---
with tab1:
    st.header("Scaling Law Plots (Real-time)")
    st.markdown("Calculates the scaling laws based on the currently available checkpoints.")
    
    checkpoints = ["tiny", "small", "medium", "large"]
    losses = []
    params = []
    names = []
    
    for c in checkpoints:
        ckpt_path = os.path.join('weights', f'{c}_ckpt.pt')
        if os.path.exists(ckpt_path):
            try:
                ckpt = torch.load(ckpt_path, map_location='cpu')
                val_loss = ckpt['best_val_loss']
                args = ckpt['model_args']
                n_layer, n_head, n_embd = args['n_layer'], args['n_head'], args['n_embd']
                vocab_size = args['vocab_size']
                
                token_emb = vocab_size * n_embd
                pos_emb = args['block_size'] * n_embd
                attn = 4 * n_embd * n_embd
                mlp = 8 * n_embd * n_embd
                ln = 4 * n_embd
                block = attn + mlp + ln
                total_params = pos_emb + (block * n_layer)
                total_params += token_emb + (2 * n_embd)
                
                losses.append(val_loss)
                params.append(total_params)
                names.append(c)
            except Exception as e:
                pass

    if len(losses) >= 2:
        losses = np.array(losses)
        params = np.array(params)
        
        log_N = np.log10(params)
        log_L = np.log10(losses)
        slope, intercept = np.polyfit(log_N, log_L, 1)
        alpha = -slope
        
        st.success(f"### Estimated Scaling Exponent ($\\alpha$): {alpha:.4f}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("1. Log-Log Plot (Standard)")
            fig1, ax1 = plt.subplots(figsize=(6,4))
            ax1.plot(params, losses, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)
            ax1.set_xscale('log')
            ax1.set_yscale('log')
            for i, name in enumerate(names):
                ax1.annotate(name, (params[i], losses[i]), textcoords="offset points", xytext=(0,10), ha='center')
            ax1.set_xlabel('Parameters (N)')
            ax1.set_ylabel('Validation Loss (L)')
            ax1.grid(True, which="both", ls="-", alpha=0.5)
            st.pyplot(fig1)
            
        with col2:
            st.subheader("2. Linearized Plot (Log10 space)")
            fig2, ax2 = plt.subplots(figsize=(6,4))
            ax2.plot(log_N, log_L, marker='o', linestyle='', color='r', markersize=8, label="Actual")
            
            x_fit = np.linspace(min(log_N)-0.1, max(log_N)+0.1, 10)
            y_fit = slope * x_fit + intercept
            ax2.plot(x_fit, y_fit, linestyle='--', color='k', label=f"Fit ($\\alpha$={alpha:.4f})")
            
            for i, name in enumerate(names):
                ax2.annotate(name, (log_N[i], log_L[i]), textcoords="offset points", xytext=(0,10), ha='center')
                
            ax2.set_xlabel('Log10(Parameters)')
            ax2.set_ylabel('Log10(Val Loss)')
            ax2.grid(True)
            ax2.legend()
            st.pyplot(fig2)
            
        st.subheader("Current Checkpoint Data")
        data = {"Model": names, "Parameters": params, "Best Val Loss": losses}
        st.table(data)
    else:
        st.info("Train at least 2 models to see the Scaling Law plot.")

# --- TAB 2: Training Center ---
with tab2:
    st.header("Background Training Controller")
    st.markdown("Start, resume, and monitor the training of your models locally.")
    
    col_t1, col_t2 = st.columns([1, 2])
    
    with col_t1:
        st.subheader("Controls")
        selected_model = st.selectbox("Model to Train", ["tiny", "small", "medium", "large"])
        init_from = st.radio("Initialization", ["scratch", "resume"], help="scratch will wipe previous training progress for this model.")
        max_iters_input = st.number_input("Target Max Iterations", min_value=10, max_value=100000, value=500, step=50)
        
        def clear_model_data(models):
            for m in models:
                files = [f"weights/{m}_ckpt.pt", f"weights/{m}_metrics.jsonl", f"weights/{m}_eval.jsonl"]
                for file in files:
                    if os.path.exists(file):
                        try: os.remove(file)
                        except: pass

        def start_process(cmd):
            try:
                CREATE_NEW_PROCESS_GROUP = 0x00000200
                p = subprocess.Popen(cmd, shell=True, creationflags=CREATE_NEW_PROCESS_GROUP)
                with open("training_pid.txt", "w") as f:
                    f.write(str(p.pid))
            except Exception as e:
                st.error(f"Failed to start: {e}")

        def stop_train():
            if os.path.exists("training_pid.txt"):
                with open("training_pid.txt", "r") as f:
                    pid = int(f.read().strip())
                try:
                    import signal
                    os.kill(pid, signal.CTRL_BREAK_EVENT)
                except Exception:
                    subprocess.call(['taskkill', '/F', '/T', '/PID', str(pid)])
                os.remove("training_pid.txt")
            if os.path.exists("current_training_model.txt"):
                os.remove("current_training_model.txt")

        st.markdown("---")
        
        if st.button("▶️ Train Selected Model", use_container_width=True):
            stop_train()
            if init_from == "scratch":
                clear_model_data([selected_model])
            with open("current_training_model.txt", "w") as f:
                f.write(selected_model)
            cmd = f'python train.py --config config/train_{selected_model}.py --init_from {init_from} --max_iters {max_iters_input}'
            start_process(cmd)
            st.success(f"Started training {selected_model}.")
            time.sleep(1)
            st.rerun()

        if st.button("🚀 Auto-Train All Sequentially", use_container_width=True, type="primary"):
            stop_train()
            if init_from == "scratch":
                clear_model_data(["tiny", "small", "medium", "large"])
            cmd = f'python train_sequential.py --models tiny small medium large --max_iters {max_iters_input} --init_from {init_from}'
            start_process(cmd)
            st.success(f"Started sequential training for all models up to {max_iters_input} iterations!")
            time.sleep(1)
            st.rerun()
            
        if st.button("🛑 Stop Training", use_container_width=True):
            stop_train()
            st.warning("Training stopped.")
            time.sleep(1)
            st.rerun()
            
        if os.path.exists("training_pid.txt"):
            st.info("🟢 Training is currently running. Metrics will auto-refresh...")
        else:
            st.markdown("🔴 Training is inactive.")

        st.markdown("---")
        st.markdown("**Current Training Progress**")
        for m in ["tiny", "small", "medium", "large"]:
            cur_iter = 0
            
            # Real-time check via metrics
            metrics_file = f"weights/{m}_metrics.jsonl"
            if os.path.exists(metrics_file):
                try:
                    with open(metrics_file, "r") as f:
                        lines = f.readlines()
                        if lines:
                            last_log = json.loads(lines[-1].strip())
                            cur_iter = last_log.get("iter", 0)
                except:
                    pass
            
            # Fallback to checkpoint
            if cur_iter == 0:
                ckpt_path = f"weights/{m}_ckpt.pt"
                if os.path.exists(ckpt_path):
                    try:
                        ckpt = torch.load(ckpt_path, map_location='cpu')
                        cur_iter = ckpt.get('iter_num', 0)
                    except:
                        pass
                        
            st.write(f"- **{m.upper()}**: `{cur_iter}` / {max_iters_input} iters")

    with col_t2:
        # Dynamically switch active model
        display_model = selected_model
        if os.path.exists("current_training_model.txt"):
            try:
                with open("current_training_model.txt", "r") as f:
                    display_model = f.read().strip()
            except:
                pass
                
        st.subheader(f"Live Metrics Monitoring ({display_model.upper()})")
        metrics_file = f"weights/{display_model}_metrics.jsonl"
        eval_file = f"weights/{display_model}_eval.jsonl"
        
        metrics_data = []
        eval_data = []
        
        if os.path.exists(metrics_file):
            with open(metrics_file, "r") as f:
                for line in f:
                    try: metrics_data.append(json.loads(line))
                    except: pass
        if os.path.exists(eval_file):
            with open(eval_file, "r") as f:
                for line in f:
                    try: eval_data.append(json.loads(line))
                    except: pass
                        
        if len(metrics_data) > 0:
            st.markdown("**Train Loss**")
            iters = [d["iter"] for d in metrics_data]
            losses = [d["loss"] for d in metrics_data]
            st.line_chart(dict(zip(iters, losses)))
        else:
            st.write("No metrics data yet. Start training!")
            
        if len(eval_data) > 0:
            st.markdown("**Validation Loss**")
            eval_iters = [d["iter"] for d in eval_data]
            val_losses = [d["val_loss"] for d in eval_data]
            st.line_chart(dict(zip(eval_iters, val_losses)))
            
        if st.button("Refresh Metrics"):
            st.rerun()
            
        if os.path.exists("training_pid.txt"):
            time.sleep(2)
            st.rerun()

# --- TAB 3: Playground ---
with tab3:
    st.header("Interactive Generation")
    col_p1, col_p2 = st.columns([1, 3])
    with col_p1:
        st.subheader("Settings")
        model_selection = st.selectbox("Select Checkpoint", ["tiny", "small", "medium", "large", "Compare All"])
        temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=0.8, step=0.1)
        max_tokens = st.slider("Max New Tokens", min_value=10, max_value=200, value=50, step=10)
        top_k = st.slider("Top K", min_value=1, max_value=100, value=10, step=1)
        
    with col_p2:
        st.subheader("Prompt")
        prompt = st.text_area("Enter your action or system prompt:", "[SYSTEM] 깊은 숲속에 도달했습니다. 무기는 부러진 검뿐입니다. 당신의 다음 행동은?")
        
        if st.button("Generate Text"):
            with st.spinner("Generating..."):
                models_to_run = ["tiny", "small", "medium", "large"] if model_selection == "Compare All" else [model_selection]
                for m in models_to_run:
                    st.markdown(f"**=== Model: {m.upper()} ===**")
                    model, meta, status = load_model_and_meta(m)
                    if model is None:
                        st.error(status)
                    else:
                        out_text = generate_text(model, meta, prompt, max_tokens, temperature, top_k)
                        st.info(out_text)
