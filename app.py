from flask import Flask, render_template, Response, stream_with_context
import svm_model

app = Flask(__name__)

@app.route('/')
def dashboard():
    return render_template('index.html')

@app.route('/stream_train')
def stream_train():
    # stream_with_context allows the generator to run while sending data to client
    return Response(stream_with_context(svm_model.run_analysis_stream()), 
                    mimetype='text/event-stream')

if __name__ == '__main__':
    app.run(debug=True, threaded=True)