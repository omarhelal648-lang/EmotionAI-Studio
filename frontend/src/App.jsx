import { useEffect, useState } from "react";
import {
  BrainCircuit, Sparkles, Activity, MessageSquareText,
  BarChart3, Zap, Heart, Send, LoaderCircle,
  CheckCircle2, AlertCircle, RotateCcw, UploadCloud,
  FileAudio, Languages
} from "lucide-react";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip,
  ResponsiveContainer, Cell
} from "recharts";
import "./App.css";

// Backend is running on port 8001
const API = "http://127.0.0.1:8001";

function App() {
  const [text, setText] = useState("");
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [apiStatus, setApiStatus] = useState("checking");
  const [error, setError] = useState("");
  const [device, setDevice] = useState("Unknown");

  // Audio analysis state
  const [audioFile, setAudioFile] = useState(null);
  const [audioLoading, setAudioLoading] = useState(false);
  const [audioError, setAudioError] = useState("");
  const [transcription, setTranscription] = useState("");
  const [audioLanguage, setAudioLanguage] = useState("");

  useEffect(() => {
    fetch(`${API}/health`)
      .then(res => {
        if (!res.ok) throw new Error("API unavailable");
        return res.json();
      })
      .then(data => {
        setApiStatus("online");
        setDevice(data.device || "Unknown");
      })
      .catch(() => setApiStatus("offline"));
  }, []);

  async function analyze() {
    if (!text.trim()) {
      setError("Please enter some text first.");
      return;
    }

    setLoading(true);
    setError("");
    setResults([]);
    setTranscription("");

    try {
      const response = await fetch(`${API}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction request failed");
      }

      if (data.error) throw new Error(data.error);

      setResults(data.predictions || []);
      setDevice(data.device || "Unknown");
    } catch (err) {
      setError(err.message || "Could not connect to the AI server.");
    } finally {
      setLoading(false);
    }
  }

  function chooseAudio(event) {
    const selectedFile = event.target.files?.[0];

    setAudioError("");
    setTranscription("");
    setAudioLanguage("");
    setResults([]);

    if (!selectedFile) {
      setAudioFile(null);
      return;
    }

    const allowedExtensions = [".wav", ".mp3", ".flac", ".m4a", ".ogg"];
    const extension = selectedFile.name
      .substring(selectedFile.name.lastIndexOf("."))
      .toLowerCase();

    if (!allowedExtensions.includes(extension)) {
      setAudioFile(null);
      setAudioError("Unsupported format. Please choose WAV, MP3, FLAC, M4A or OGG.");
      event.target.value = "";
      return;
    }

    if (selectedFile.size > 25 * 1024 * 1024) {
      setAudioFile(null);
      setAudioError("File is too large. Maximum size is 25 MB.");
      event.target.value = "";
      return;
    }

    setAudioFile(selectedFile);
  }

  async function analyzeAudio() {
    if (!audioFile) {
      setAudioError("Please choose an audio file first.");
      return;
    }

    setAudioLoading(true);
    setAudioError("");
    setError("");
    setResults([]);
    setTranscription("");

    try {
      const formData = new FormData();
      formData.append("file", audioFile);

      const response = await fetch(`${API}/analyze-audio`, {
        method: "POST",
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Audio analysis failed.");
      }

      setTranscription(data.transcription || "");
      setAudioLanguage(data.language || "Unknown");
      setText(data.transcription || "");
      setResults(data.predictions || []);
      setDevice(data.device || "Unknown");
    } catch (err) {
      setAudioError(
        err.message || "Could not analyze this audio. Check that the API is running."
      );
    } finally {
      setAudioLoading(false);
    }
  }

  const topResults = results.slice(0, 8);
  const detected = results.filter(item => item.score >= 50);
  const bestEmotion = results[0];

  const samples = [
    "I am so happy because I achieved my dream!",
    "I feel scared and worried about my future.",
    "I am grateful for everyone who supports me."
  ];

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><BrainCircuit size={25} /></div>
          <div>
            <h2>Emotion<span>AI</span></h2>
            <small>INTELLIGENCE STUDIO</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <div className="nav-item active">
          <Activity size={18} /> Emotion Analyzer
        </div>
        <div className="nav-item">
          <BarChart3 size={18} /> Analytics
          <span className="soon">LIVE</span>
        </div>
        <div className="nav-item">
          <MessageSquareText size={18} /> Text Analysis
        </div>

        <div className="sidebar-bottom">
          <div className="model-card">
            <div className="model-heading">
              <BrainCircuit size={18} />
              <span>AI MODEL</span>
            </div>
            <h3>DistilBERT</h3>
            <p>36 emotion categories</p>
            <div className="model-status">
              <span className="green-dot" /> Model connected
            </div>
          </div>
          <div className="sidebar-footer">POWERED BY DISTILBERT</div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> Emotion Analyzer</div>
          <div className={`connection ${apiStatus}`}>
            <span className="status-dot" />
            {apiStatus === "online" ? "API Connected" :
             apiStatus === "offline" ? "API Offline" : "Connecting..."}
          </div>
        </header>

        <div className="content">
          <section className="welcome">
            <div>
              <div className="eyebrow"><Sparkles size={14} /> AI-POWERED EMOTION INTELLIGENCE</div>
              <h1>Understand the <span>emotion</span><br />behind every word.</h1>
              <p>Analyze text and audio with your AI models and discover emotional patterns across 36 categories.</p>
            </div>
            <div className="hero-icon"><BrainCircuit size={76} strokeWidth={1.1} /></div>
          </section>

          <section className="stats">
            <div className="stat-card">
              <div className="stat-icon purple"><BrainCircuit /></div>
              <div><span>AI MODEL</span><h3>DistilBERT</h3><small>Fine-tuned model</small></div>
            </div>
            <div className="stat-card">
              <div className="stat-icon blue"><Heart /></div>
              <div><span>EMOTION CLASSES</span><h3>36</h3><small>Available labels</small></div>
            </div>
            <div className="stat-card">
              <div className="stat-icon cyan"><Zap /></div>
              <div><span>COMPUTE DEVICE</span><h3>{device.toUpperCase()}</h3><small>Active inference device</small></div>
            </div>
            <div className="stat-card">
              <div className="stat-icon green"><Activity /></div>
              <div><span>API STATUS</span><h3>{apiStatus === "online" ? "Online" : apiStatus === "offline" ? "Offline" : "Checking"}</h3><small>Local connection</small></div>
            </div>
          </section>

          {/* Audio upload and speech-to-text */}
          <section className="panel audio-panel">
            <div className="panel-title">
              <div><FileAudio size={19} /><h2>Audio Emotion Analyzer</h2></div>
              <span className="tag">WHISPER + DISTILBERT</span>
            </div>

            <p className="panel-description">
              Upload an audio recording. Whisper converts speech into text,
              then DistilBERT analyzes the emotions in the transcript.
            </p>

            <label className="field-label">UPLOAD AUDIO FILE</label>

            <div className="audio-upload-area">
              <input
                id="audio-upload"
                className="audio-file-input"
                type="file"
                accept=".wav,.mp3,.flac,.m4a,.ogg,audio/*"
                onChange={chooseAudio}
                disabled={audioLoading}
              />

              <label htmlFor="audio-upload" className="audio-select-btn">
                <UploadCloud size={20} />
                <span>Choose Audio File</span>
              </label>

              <div className="audio-file-info">
                {audioFile ? (
                  <>
                    <FileAudio size={18} />
                    <span>{audioFile.name}</span>
                    <small>{(audioFile.size / (1024 * 1024)).toFixed(2)} MB</small>
                  </>
                ) : (
                  <span className="audio-placeholder">
                    WAV, MP3, FLAC, M4A or OGG · Maximum 25 MB
                  </span>
                )}
              </div>
            </div>

            {audioError && (
              <div className="error-message audio-error">
                <AlertCircle size={16} /> {audioError}
              </div>
            )}

            <button
              className="analyze-btn audio-analyze-btn"
              onClick={analyzeAudio}
              disabled={audioLoading || !audioFile || apiStatus !== "online"}
            >
              {audioLoading ? (
                <><LoaderCircle className="spin" size={18} /> Transcribing & Analyzing...</>
              ) : (
                <><Sparkles size={18} /> Analyze Audio <Send size={16} /></>
              )}
            </button>

            {transcription && (
              <div className="transcription-box">
                <div className="transcription-heading">
                  <div><MessageSquareText size={17} /><strong>Speech Transcription</strong></div>
                  <span><Languages size={14} /> {audioLanguage}</span>
                </div>
                <p>{transcription}</p>
              </div>
            )}
          </section>

          <section className="analyzer-grid">
            <div className="panel input-panel">
              <div className="panel-title">
                <div><MessageSquareText size={19} /><h2>Text Emotion Analyzer</h2></div>
                <span className="tag">MULTI-LABEL</span>
              </div>
              <p className="panel-description">Enter any English text and let AI identify the emotions within it.</p>

              <label className="field-label">YOUR TEXT</label>
              <textarea
                value={text}
                onChange={e => setText(e.target.value)}
                placeholder="Type or paste your text here..."
                maxLength={3000}
              />
              <div className="text-meta">
                <span>{text.length} / 3000 characters</span>
                <button className="clear-btn" onClick={() => {
                  setText("");
                  setResults([]);
                  setError("");
                  setTranscription("");
                }}>
                  <RotateCcw size={13} /> Clear
                </button>
              </div>

              <div className="examples">
                <span>TRY AN EXAMPLE</span>
                {samples.map((sample, i) => (
                  <button key={i} onClick={() => {
                    setText(sample);
                    setError("");
                  }}>
                    {sample}
                  </button>
                ))}
              </div>

              {error && <div className="error-message"><AlertCircle size={16} /> {error}</div>}

              <button className="analyze-btn" onClick={analyze} disabled={loading || apiStatus !== "online"}>
                {loading ? <><LoaderCircle className="spin" size={18} /> Analyzing...</> :
                  <><Sparkles size={18} /> Analyze Emotions <Send size={16}/></>}
              </button>
            </div>

            <div className="panel result-panel">
              <div className="panel-title">
                <div><Activity size={19} /><h2>Analysis Results</h2></div>
                {results.length > 0 && <span className="tag success">COMPLETED</span>}
              </div>

              {results.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-icon"><BrainCircuit size={38} /></div>
                  <h3>Ready to analyze</h3>
                  <p>Your emotion analysis results will appear here after you submit text or audio.</p>
                  <div className="empty-hint"><Sparkles size={14} /> AI-powered predictions</div>
                </div>
              ) : (
                <>
                  <div className="primary-result">
                    <span>DOMINANT EMOTION</span>
                    <div className="dominant-row">
                      <h2>{bestEmotion.emotion}</h2>
                      <strong>{bestEmotion.score.toFixed(1)}%</strong>
                    </div>
                    <div className="progress-track"><div style={{width: `${bestEmotion.score}%`}} /></div>
                  </div>
                  <div className="result-summary">
                    <div><strong>{detected.length}</strong><span>Emotions ≥50%</span></div>
                    <div><strong>{results.length}</strong><span>Total labels</span></div>
                  </div>
                  <div className="result-note">
                    <CheckCircle2 size={15} /> Predictions generated by your local model.
                  </div>
                </>
              )}
            </div>
          </section>

          {results.length > 0 && (
            <section className="panel chart-panel">
              <div className="panel-title">
                <div><BarChart3 size={19} /><h2>Emotion Confidence Scores</h2></div>
                <span className="tag">TOP 8</span>
              </div>
              <p className="panel-description">Highest scoring emotion predictions.</p>
              <div className="chart-wrap">
                <ResponsiveContainer width="100%" height={290}>
                  <BarChart data={topResults} layout="vertical" margin={{left: 15, right: 25}}>
                    <XAxis type="number" domain={[0, 100]} tick={{fill: "#8490a5", fontSize: 11}} unit="%" />
                    <YAxis type="category" dataKey="emotion" width={105} tick={{fill: "#c5ccda", fontSize: 12}} />
                    <Tooltip
                      formatter={value => [`${Number(value).toFixed(2)}%`, "Score"]}
                      contentStyle={{background: "#171e2c", border: "1px solid #30394b", borderRadius: 10, color: "#fff"}}
                    />
                    <Bar dataKey="score" radius={[0, 6, 6, 0]} barSize={19}>
                      {topResults.map((entry, index) => (
                        <Cell key={entry.emotion} fill={index === 0 ? "#9b8cff" : "#5867b5"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}

          {results.length > 0 && (
            <section className="panel all-results">
              <div className="panel-title">
                <div><Heart size={19} /><h2>All 36 Emotion Categories</h2></div>
                <span className="tag">FULL BREAKDOWN</span>
              </div>
              <div className="emotion-grid">
                {results.map(item => (
                  <div className="emotion-item" key={item.emotion}>
                    <div className="emotion-info">
                      <span>{item.emotion}</span>
                      <strong>{item.score.toFixed(1)}%</strong>
                    </div>
                    <div className="mini-track"><div style={{width: `${item.score}%`}} /></div>
                  </div>
                ))}
              </div>
            </section>
          )}

          <footer className="footer">
            <span>EmotionAI Studio · Local AI Environment</span>
            <span>Built with Whisper, DistilBERT & React</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

export default App;
