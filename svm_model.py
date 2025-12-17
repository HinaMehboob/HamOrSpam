import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import re
import json
import time
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Text Data Preparation (HARD MODE)
def load_and_preprocess_text():
    yield "🔄 Connecting to dataset URL..."
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
    
    yield f"✅ Loaded {len(df)} messages."
    
    y = np.where(df['label'] == 'spam', 1, -1)
    
    yield "🔨 Building Vocabulary (Top 100 words)..."
    vocab_count = {}
    clean_messages = []
    
    for msg in df['message']:
        msg = re.sub(r'[^\w\s]', '', msg).lower()
        words = msg.split()
        clean_messages.append(words)
        for w in words:
            vocab_count[w] = vocab_count.get(w, 0) + 1
            
    sorted_vocab = sorted(vocab_count.items(), key=lambda x: x[1], reverse=True)[:100]
    vocab_map = {word: i for i, (word, count) in enumerate(sorted_vocab)}
    vocab_size = len(vocab_map)
    
    yield f"📚 Vocabulary built: {vocab_size} unique tokens."
    
    n_samples = len(df)
    X = np.zeros((n_samples, vocab_size))
    
    yield "🔢 Vectorizing text (Bag of Words)..."
    for i, words in enumerate(clean_messages):
        for w in words:
            if w in vocab_map:
                X[i, vocab_map[w]] = 1 
                
    yield "⚠️ Injecting Gaussian Noise (Hard Mode)..."
    np.random.seed(42)
    noise = np.random.normal(0, 0.4, X.shape)
    X = X + noise

    yield "✂️ Splitting Train/Test sets..."
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    split_idx = int(0.8 * len(indices))
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    return X_train, y_train, X_test, y_test


# 2. Manual SVM Class (With Progress Yielding)
class ManualSVM:
    def __init__(self, name, lr=0.01, lambda_param=0.01, n_epochs=20, loss_type='hinge'):
        self.name = name
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_epochs = n_epochs
        self.loss_type = loss_type
        self.w = None
        self.b = None
        self.loss_history = []

    def fit_stream(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.random.randn(n_features) * 0.01
        self.b = 0

        for epoch in range(self.n_epochs):
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            total_loss = 0
            
            for i in indices:
                x_i = X[i]
                target = y[i]
                score = np.dot(x_i, self.w) + self.b
                
                dw = np.zeros(n_features)
                db = 0
                loss = 0

                if self.loss_type == 'hinge':
                    margin = 1 - (target * score)
                    if margin > 0:
                        loss = margin
                        dw = -target * x_i
                        db = -target
                elif self.loss_type == 'squared_hinge':
                    margin = 1 - (target * score)
                    if margin > 0:
                        loss = margin ** 2
                        dw = 2 * margin * (-target * x_i)
                        db = 2 * margin * (-target)
                elif self.loss_type == 'logistic':
                    score = np.clip(score, -20, 20)
                    exp_term = np.exp(-target * score)
                    loss = np.log(1 + exp_term)
                    coeff = -target * (exp_term / (1 + exp_term))
                    dw = coeff * x_i
                    db = coeff

                dw += 2 * self.lambda_param * self.w
                self.w -= self.lr * dw
                self.b -= self.lr * db
                total_loss += loss

            avg_loss = total_loss / n_samples
            self.loss_history.append(avg_loss)
            
            # Yield progress every 5 epochs or first/last
            if epoch == 0 or (epoch + 1) % 5 == 0:
                yield f"   🔹 {self.name}: Epoch {epoch+1}/{self.n_epochs} | Loss: {avg_loss:.4f}"
            
            # Tiny sleep to make the UI update visible to human eye
            time.sleep(0.05)

    def predict(self, X):
        return np.sign(np.dot(X, self.w) + self.b)

# 3. Streaming Analysis Function
def get_plot_url(fig):
    img = io.BytesIO()
    fig.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode()

def run_analysis_stream():
    # Phase 1: Data Prep
    # We use 'yield from' to pass up messages from the data loader
    data_gen = load_and_preprocess_text()
    
    # We have to iterate the generator manually to separate messages from returned data
    # (A bit of a hack for Python generators, but works reliably)
    messages = []
    data_result = None
    
    try:
        gen = load_and_preprocess_text()
        while True:
            val = next(gen)
            if isinstance(val, tuple): # This is the final return (X_train, etc)
                data_result = val
                break
            else:
                yield f"data:{json.dumps({'type': 'log', 'msg': val})}\n\n"
    except StopIteration as e:
        data_result = e.value

    if not data_result:
        yield f"data:{json.dumps({'type': 'log', 'msg': '❌ Error loading data'})}\n\n"
        return

    X_train, y_train, X_test, y_test = data_result

    results = []
    loss_fig, loss_ax = plt.subplots(figsize=(8, 5))
    
    # Phase 2: Train Manual Models
    losses = ['hinge', 'squared_hinge', 'logistic']
    models = {}
    


    for loss_name in losses:
        yield f"data:{json.dumps({'type': 'log', 'msg': f'🚀 Starting Training: {loss_name.upper()} Loss'})}\n\n"
        
        svm = ManualSVM(name=loss_name, loss_type=loss_name, n_epochs=20, lr=0.05)

        if loss_name == 'squared_hinge':
            current_lr = 0.002 
        else:
            current_lr = 0.05
        
        # Stream the training loop
        for progress_msg in svm.fit_stream(X_train, y_train):
            yield f"data:{json.dumps({'type': 'log', 'msg': progress_msg})}\n\n"
            
        acc = accuracy_score(y_test, svm.predict(X_test))
        models[loss_name] = svm
        results.append({'name': f"Manual ({loss_name})", 'acc': round(acc, 4)})
        loss_ax.plot(svm.loss_history, label=loss_name)
        yield f"data:{json.dumps({'type': 'log', 'msg': f'✅ {loss_name} Finished. Accuracy: {acc*100:.2f}%'})}\n\n"

    # Phase 3: Sklearn
    yield f"data:{json.dumps({'type': 'log', 'msg': '🤖 Training Scikit-Learn (Reference Model)...'})}\n\n"
    sk_svm = SVC(kernel='linear')
    sk_svm.fit(X_train, y_train)
    sk_acc = accuracy_score(y_test, sk_svm.predict(X_test))
    results.append({'name': "Sklearn Library", 'acc': round(sk_acc, 4)})
    yield f"data:{json.dumps({'type': 'log', 'msg': f'✅ Sklearn Finished. Accuracy: {sk_acc*100:.2f}%'})}\n\n"

    # Phase 4: Finalize
    loss_ax.legend()
    loss_ax.set_title("Training Loss Convergence")
    loss_ax.grid(True)
    loss_plot = get_plot_url(loss_fig)
    plt.close(loss_fig)

    # Send Final Payload
    final_payload = {
        'type': 'result',
        'metrics': results,
        'loss_chart': loss_plot
    }
    yield f"data:{json.dumps(final_payload)}\n\n"