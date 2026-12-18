import { useEffect, useRef, useState } from "react";
import {
  fetchSessions,
  fmt,
  pct,
  predictStress,
  translateText,
} from "../api";

const CLIENT_OPTIONS = [
  { id: "client_1", label: "client_1 — Abuse & Domestic Violence" },
  { id: "client_2", label: "client_2 — Anxiety & General Stress" },
  { id: "client_3", label: "client_3 — Financial & Housing Distress" },
  { id: "client_4", label: "client_4 — PTSD & Trauma Support" },
  { id: "client_5", label: "client_5 — Social & Relationships" },
];

const SAMPLE_TEXTS = [
  {
    label: "Clear Stress Example",
    text: "I have barely slept all week, my chest feels tight every morning, and I feel completely overwhelmed by constant panic and deadlines.",
  },
  {
    label: "Clear Non-Stress Example",
    text: "Spent a calm Sunday morning cooking breakfast, taking a walk outside, and catching up with an old college friend over coffee.",
  },
  {
    label: "Borderline / Uncertain Example",
    text: "Work has been unusually busy lately and I have a lot on my plate, though I think I might figure things out next week.",
  },
];

function PredictionResultCard({ result }) {
  if (!result) return null;

  const isStress = result.prediction === "Stress";
  const probStress = result.probabilities?.stress ?? 0;
  const probNonStress = result.probabilities?.non_stress ?? 0;

  return (
    <div className="panel">
      <h3>Prediction & Reliability Assessment</h3>
      <p className="panel-subtitle">
        Model: {result.model_used} | Calibration Temperature T ={" "}
        {result.calibration_temperature} | Threshold τ ={" "}
        {result.confidence_threshold.toFixed(2)}
      </p>

      <div className={`result-banner ${isStress ? "stress" : "non-stress"}`}>
        <div>
          <span className="eyebrow">CALIBRATED CLASSIFICATION</span>
          <h2>{result.prediction}</h2>
        </div>

        <div style={{ textAlign: "right" }}>
          <span
            className={`badge ${
              result.needs_human_review
                ? "badge-amber"
                : isStress
                ? "badge-red"
                : "badge-teal"
            }`}
          >
            {result.needs_human_review
              ? "HUMAN REVIEW REQUIRED"
              : "CONFIDENCE THRESHOLD PASSED"}
          </span>

          <div
            style={{
              fontSize: "12px",
              color: "#55657a",
              marginTop: "6px",
            }}
          >
            Calibrated Confidence: <strong>{pct(result.confidence)}</strong>
          </div>
        </div>
      </div>

      <div style={{ fontSize: "12px", color: "#55657a", marginTop: "6px" }}>
        Confidence Category: <strong>{result.reliability_level}</strong>
      </div>

      {result.needs_human_review && (
        <div
          className="notice warning"
          style={{ marginTop: 0, marginBottom: "16px" }}
        >
          <strong>Human-Review Warning (Uncertain Prediction)</strong>
          <p>{result.warning}</p>
        </div>
      )}

      <div className="two-col-grid">
        <div>
          <div className="bar-row">
            <div className="bar-meta">
              <span>P(Stress)</span>
              <strong>{pct(probStress)}</strong>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill red"
                style={{ width: `${(probStress * 100).toFixed(1)}%` }}
              />
            </div>
          </div>

          <div className="bar-row">
            <div className="bar-meta">
              <span>P(Non-Stress)</span>
              <strong>{pct(probNonStress)}</strong>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{ width: `${(probNonStress * 100).toFixed(1)}%` }}
              />
            </div>
          </div>
        </div>

        <div>
          <div className="bar-row">
            <div className="bar-meta">
              <span>Entropy-Based Reliability Score (1 − Entropy)</span>
              <strong>{pct(result.reliability_score)}</strong>
            </div>
            <div className="bar-track">
              <div
                className={`bar-fill ${
                  result.needs_human_review ? "amber" : ""
                }`}
                style={{
                  width: `${(result.reliability_score * 100).toFixed(1)}%`,
                }}
              />
            </div>
          </div>

          <div className="bar-row">
            <div className="bar-meta">
              <span>Normalized Predictive Entropy (0=Certain, 1=Max)</span>
              <strong>{fmt(result.normalized_entropy)}</strong>
            </div>
            <div className="bar-track">
              <div
                className={`bar-fill ${
                  result.normalized_entropy > 0.7 ? "amber" : "navy"
                }`}
                style={{
                  width: `${(result.normalized_entropy * 100).toFixed(1)}%`,
                }}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="notice" style={{ marginTop: "8px" }}>
        <strong>Research Scope Notice</strong>
        <p>{result.disclaimer}</p>
      </div>
    </div>
  );
}

/* ============================================================================
   8. LIVE TEXT STRESS DETECTION
   ============================================================================ */

export function StressDetectionView() {
  const [text, setText] = useState("");
  const [modelType, setModelType] = useState("personalized_ditto");
  const [clientId, setClientId] = useState("client_2");
  const [threshold, setThreshold] = useState(0.75);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [sessions, setSessions] = useState(null);

  const loadSessions = () => {
    fetchSessions()
      .then((res) => setSessions(res))
      .catch(() => {});
  };

  useEffect(() => {
    loadSessions();
  }, []);

  async function handlePredict(e) {
    e.preventDefault();

    if (!text.trim()) {
      setError("Please enter some text before running stress detection.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const res = await predictStress({
        text: text.trim(),
        model_type: modelType,
        client_id: clientId,
        confidence_threshold: threshold,
        source: "text",
        language: "en",
        input_language: "en",
      });

      setResult(res);
      loadSessions();
    } catch (err) {
      setError(err.message || "Prediction request failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <div className="welcome">
        <div>
          <div className="eyebrow">LIVE CALIBRATED INFERENCE</div>
          <h1>Stress Detection</h1>
          <p>
            Run real-time binary Stress / Non-Stress inference with RoBERTa +
            LoRA, Temperature Scaling, entropy estimation, and human-review
            flagging.
          </p>
        </div>

        <div className="project-tag">
          <span className="status-dot"></span>
          Raw Text Never Stored
        </div>
      </div>

      <form className="panel" onSubmit={handlePredict}>
        <h3>Inference Configuration & Input Text</h3>
        <p className="panel-subtitle">
          Select model paradigm, personalized client adapter, and confidence
          threshold
        </p>

        <div className="form-grid">
          <div className="field">
            <label>Model Variant</label>
            <select
              value={modelType}
              onChange={(e) => setModelType(e.target.value)}
            >
              <option value="personalized_ditto">
                Ditto-LoRA Personalized (Recommended)
              </option>
              <option value="personalized_fedper">
                FedPer-LoRA Personalized
              </option>
              <option value="federated_global">FedAvg Global Model</option>
              <option value="centralized_lora">
                Centralized Baseline (Upper Bound)
              </option>
            </select>
          </div>

          <div className="field">
            <label>Personalized Client Adapter</label>
            <select
              value={clientId}
              onChange={(e) => setClientId(e.target.value)}
              disabled={
                !["personalized_ditto", "personalized_fedper"].includes(
                  modelType
                )
              }
            >
              {CLIENT_OPTIONS.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label>
              Human-Review Threshold (τ = {Number(threshold).toFixed(2)})
            </label>
            <input
              type="range"
              min="0.50"
              max="0.95"
              step="0.05"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="field">
          <label>Text Input</label>
          <textarea
            placeholder="Enter a statement or reflection to evaluate for text-based stress indicators..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>

        <div className="btn-row">
          <button type="submit" className="btn-primary" disabled={loading}>
            {loading ? "Running RoBERTa + LoRA..." : "Analyze Stress & Reliability"}
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => {
              setText("");
              setResult(null);
              setError("");
            }}
          >
            Clear
          </button>

          {SAMPLE_TEXTS.map((s) => (
            <button
              type="button"
              key={s.label}
              className="btn-secondary"
              onClick={() => {
                setText(s.text);
                setResult(null);
                setError("");
              }}
            >
              Load: {s.label}
            </button>
          ))}
        </div>

        {error && (
          <div className="notice danger">
            <strong>Error</strong>
            <p>{error}</p>
          </div>
        )}
      </form>

      <PredictionResultCard result={result} />

      {sessions && (
        <div className="panel">
          <h3>Privacy-Safe Session Audit Metadata</h3>
          <p className="panel-subtitle">{sessions.privacy_note}</p>

          <div className="stats-grid" style={{ marginBottom: "16px" }}>
            <div className="stat-card">
              <div className="stat-top">
                <span>Session Predictions</span>
              </div>
              <h2>{sessions.totals.predictions}</h2>
              <p>{sessions.totals.voice_requests} via Voice Assistant</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>Stress Predicted</span>
              </div>
              <h2>{sessions.totals.stress_predictions}</h2>
              <p>Metadata counter only</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>Non-Stress Predicted</span>
              </div>
              <h2>{sessions.totals.non_stress_predictions}</h2>
              <p>Metadata counter only</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>Flagged for Review</span>
              </div>
              <h2>{sessions.totals.human_review_flagged}</h2>
              <p>Low-confidence / high-entropy</p>
            </div>
          </div>

          {sessions.recent.length > 0 && (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Channel</th>
                    <th>Model</th>
                    <th>Words</th>
                    <th>Prediction</th>
                    <th>Confidence</th>
                    <th>Entropy</th>
                    <th>Human Review</th>
                  </tr>
                </thead>

                <tbody>
                  {sessions.recent.slice(0, 8).map((row) => (
                    <tr key={row.id}>
                      <td>{new Date(row.timestamp).toLocaleTimeString()}</td>
                      <td>
                        <span className="badge badge-slate">
                          {row.input_channel} ({row.language})
                        </span>
                      </td>
                      <td>{row.model_used}</td>
                      <td>{row.input_word_count}</td>
                      <td>
                        <strong>{row.prediction}</strong>
                      </td>
                      <td>{pct(row.confidence)}</td>
                      <td>{fmt(row.normalized_entropy)}</td>
                      <td>
                        <span
                          className={`badge ${
                            row.needs_human_review
                              ? "badge-amber"
                              : "badge-teal"
                          }`}
                        >
                          {row.needs_human_review ? "Flagged" : "Automated"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </>
  );
}

/* ============================================================================
   9. MULTILINGUAL VOICE ASSISTANT
   English: Direct inference
   Telugu/Hindi: Gemini translation -> English classifier -> TTS
   ============================================================================ */

export function VoiceAssistantView() {
  const [language, setLanguage] = useState("en-IN");
  const [modelType, setModelType] = useState("personalized_ditto");
  const [clientId, setClientId] = useState("client_2");
  const [threshold, setThreshold] = useState(0.75);
  const [autoSpeak, setAutoSpeak] = useState(true);

  const [transcript, setTranscript] = useState("");
  const [interimText, setInterimText] = useState("");

  const [translatedText, setTranslatedText] = useState("");
  const [translationConsent, setTranslationConsent] = useState(false);
  const [translationApproved, setTranslationApproved] = useState(false);
  const [translationLoading, setTranslationLoading] = useState(false);
  const [translationSource, setTranslationSource] = useState("");

  const [isListening, setIsListening] = useState(false);
  const [micStatus, setMicStatus] = useState(
    "Idle — click Start Microphone to speak."
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const [voices, setVoices] = useState([]);
  const [ttsStatus, setTtsStatus] = useState("");

  const recognitionRef = useRef(null);

  const SpeechRecognitionAPI =
    typeof window !== "undefined"
      ? window.SpeechRecognition || window.webkitSpeechRecognition
      : null;

  const sttSupported = Boolean(SpeechRecognitionAPI);
  const ttsSupported =
    typeof window !== "undefined" && "speechSynthesis" in window;

  const isEnglish = language === "en-IN";
  const isTelugu = language === "te-IN";
  const isHindi = language === "hi-IN";
  const requiresTranslation = !isEnglish;

  const combinedTranscript = `${transcript} ${interimText}`.trim();

  const hasCurrentTranslation =
    Boolean(translatedText.trim()) &&
    translationSource === combinedTranscript;

  const canAnalyze =
    !loading &&
    (isEnglish ||
      (hasCurrentTranslation && translationApproved));

  useEffect(() => {
    if (!ttsSupported) return;

    const loadVoices = () => {
      const list = window.speechSynthesis.getVoices() || [];
      setVoices(list);
    };

    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;

    return () => {
      window.speechSynthesis.onvoiceschanged = null;

      if (recognitionRef.current) {
        try {
          recognitionRef.current.stop();
        } catch {
          // Ignore cleanup errors.
        }
      }
    };
  }, [ttsSupported]);

  const hasEnglishVoice = voices.some((v) =>
    v.lang?.toLowerCase().startsWith("en")
  );

  const hasTeluguVoice = voices.some((v) =>
    v.lang?.toLowerCase().startsWith("te")
  );

  function clearTranslationState() {
    setTranslatedText("");
    setTranslationConsent(false);
    setTranslationApproved(false);
    setTranslationSource("");
  }

  function handleLanguageChange(nextLanguage) {
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // Ignore stop errors.
      }
    }

    setLanguage(nextLanguage);
    setIsListening(false);
    setInterimText("");
    clearTranslationState();
    setResult(null);
    setError("");
    setTtsStatus("");
    setMicStatus("Language changed. Start the microphone when ready.");
  }

  function startListening() {
    if (!SpeechRecognitionAPI) {
      setError(
        "Web Speech Recognition is not supported in this browser. Please test in Google Chrome or Microsoft Edge on Windows."
      );
      return;
    }

    setError("");

    const recognition = new SpeechRecognitionAPI();

    recognition.lang = language;
    recognition.continuous = true;
    recognition.interimResults = true;

    recognition.onstart = () => {
      setIsListening(true);

      const languageLabel = isTelugu
        ? "Telugu"
        : isHindi
        ? "Hindi"
        : "English";

      setMicStatus(`Listening in ${languageLabel} (${language})...`);
    };

    recognition.onresult = (event) => {
      let finalChunk = "";
      let interimChunk = "";

      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const piece = event.results[i][0].transcript;

        if (event.results[i].isFinal) {
          finalChunk += `${piece} `;
        } else {
          interimChunk += piece;
        }
      }

      if (finalChunk.trim()) {
        setTranscript((prev) =>
          `${prev ? `${prev.trim()} ` : ""}${finalChunk.trim()}`
        );

        clearTranslationState();
        setResult(null);
        setError("");
      }

      setInterimText(interimChunk);
    };

    recognition.onerror = (event) => {
      setIsListening(false);
      setInterimText("");

      if (event.error === "not-allowed") {
        setError(
          "Microphone permission was blocked. Allow microphone access in your browser address bar."
        );
      } else if (event.error === "no-speech") {
        setMicStatus(
          "No speech detected. Click Start Microphone and try again."
        );
      } else {
        setError(`Speech recognition error: ${event.error}`);
      }
    };

    recognition.onend = () => {
      setIsListening(false);
      setInterimText("");
      setMicStatus(
        "Microphone stopped. Review or edit the recognized text before proceeding."
      );
    };

    recognitionRef.current = recognition;

    try {
      recognition.start();
    } catch (err) {
      setIsListening(false);
      setError(err.message || "Could not start speech recognition.");
    }
  }

  function stopListening() {
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // Ignore stop errors.
      }
    }

    setIsListening(false);
    setInterimText("");
  }

  async function handleTranslateTranscript() {
    const combined = combinedTranscript;

    if (!combined) {
      setError("Please provide a transcript before translating.");
      return;
    }

    if (!translationConsent) {
      setError(
        "Please provide consent before sending your transcript to Google Gemini for translation."
      );
      return;
    }

    if (isEnglish) {
      setError("English text does not require translation.");
      return;
    }

    if (!isTelugu && !isHindi) {
      setError("The selected language is not supported for translation.");
      return;
    }

    if (isListening) {
        if (interimText.trim()) {
    		setTranscript(combined);
  	}
      stopListening();
    }

    setTranslationLoading(true);
    setError("");
    setResult(null);
    setTranslationApproved(false);
    setTranslatedText("");
    setTranslationSource("");

    try {
      const response = await translateText({
        text: combined,
        language: isTelugu ? "te" : "hi",
      });

      const translated = response.translated_text?.trim();

      if (!translated) {
        throw new Error("The translation service returned empty text.");
      }

      setTranslatedText(translated);
      setTranslationSource(combined);
      setError("");
    } catch (err) {
      setError(err.message || "Translation failed. Please try again.");
    } finally {
      setTranslationLoading(false);
    }
  }

  function buildSpokenMessage(res, langCode) {
    const confPct = Math.round((res.confidence || 0) * 100);
    const useTelugu = langCode === "te-IN";

    if (useTelugu) {
      const labelTe =
        res.prediction === "Stress"
          ? "ఒత్తిడి (Stress)"
          : "ఒత్తిడి లేదు (Non-Stress)";

      if (res.needs_human_review) {
        return `అంచనా ఫలితం ${labelTe}, నమ్మకం ${confPct} శాతం. కాలిబ్రేట్ చేసిన నమ్మకం నిర్దేశించిన పరిమితి కంటే తక్కువగా ఉంది. కాబట్టి మానవ సమీక్ష అవసరం.`;
      }

      return `అంచనా ఫలితం ${labelTe}. నమ్మకం ${confPct} శాతం. విశ్వసనీయత స్థాయి ${res.reliability_level}.`;
    }

    if (res.needs_human_review) {
      return `The text model predicts ${res.prediction} with ${confPct} percent calibrated confidence. Calibrated confidence is below the configured threshold, so this result is flagged for human review.`;
    }

    return `The text model predicts ${res.prediction} with ${confPct} percent calibrated confidence. Confidence category: ${res.reliability_level}.`;
  }

  function speakResult(resToSpeak = result) {
    if (!resToSpeak) return;

    if (!ttsSupported) {
      setTtsStatus(
        "Browser Text-to-Speech (speechSynthesis) is not supported."
      );
      return;
    }

    window.speechSynthesis.cancel();

    // Hindi currently uses English spoken output.
    // Do not assign Hindi locale to English-language text.
    const speechLanguage = isTelugu ? "te-IN" : "en-IN";

    const textToRead = buildSpokenMessage(resToSpeak, language);
    const utterance = new SpeechSynthesisUtterance(textToRead);

    utterance.lang = speechLanguage;

    const voicePrefix = isTelugu ? "te" : "en";

    const matchingVoice = voices.find((v) =>
      v.lang?.toLowerCase().startsWith(voicePrefix)
    );

    if (matchingVoice) {
      utterance.voice = matchingVoice;
      setTtsStatus(
        `Speaking using browser voice: ${matchingVoice.name} (${matchingVoice.lang})`
      );
    } else if (isTelugu) {
      setTtsStatus(
        "No Telugu TTS voice is installed. Install a Telugu speech pack or test in Edge/Chrome."
      );
    } else {
      setTtsStatus(
        isHindi
          ? "Hindi input is supported. Prediction speech output is currently in English."
          : "Speaking with default English browser voice."
      );
    }

    window.speechSynthesis.speak(utterance);
  }

  async function handleAnalyzeTranscript() {
    const combined = combinedTranscript;

    if (!combined) {
      setError(
        "No recognized text available. Speak into the microphone or type text to test."
      );
      return;
    }

    let classifierText = combined;

    if (requiresTranslation) {
      if (!hasCurrentTranslation) {
        setError(
          "Translate the current transcript into English before running stress detection."
        );
        return;
      }

      if (!translationApproved) {
        setError(
          "Please review and approve the English translation before running stress detection."
        );
        return;
      }

      classifierText = translatedText.trim();
    }

    if (isListening) {
      stopListening();
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const res = await predictStress({
        // The RoBERTa classifier receives English text only.
        text: classifierText,

        model_type: modelType,
        client_id: clientId,
        confidence_threshold: threshold,
        source: "voice",

        // Language of the classifier input.
        language: "en",

        // Original language spoken or entered by the user.
        input_language: isTelugu ? "te" : isHindi ? "hi" : "en",
      });

      setResult(res);

      if (autoSpeak) {
        speakResult(res);
      }
    } catch (err) {
      setError(err.message || "Voice text inference failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleTranscriptEdit(value) {
    setTranscript(value);
    setInterimText("");

    clearTranslationState();
    setResult(null);
    setError("");
  }

  function handleTranslationEdit(value) {
    setTranslatedText(value);
    setTranslationApproved(false);
    setResult(null);
    setError("");
  }

  function handleConsentChange(checked) {
    setTranslationConsent(checked);

    if (!checked) {
      setTranslatedText("");
      setTranslationApproved(false);
      setTranslationSource("");
      setResult(null);
    }

    setError("");
  }

  function handleClearTranscript() {
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // Ignore stop errors.
      }
    }

    if (ttsSupported) {
      window.speechSynthesis.cancel();
    }

    setTranscript("");
    setInterimText("");

    clearTranslationState();

    setIsListening(false);
    setTranslationLoading(false);
    setLoading(false);
    setResult(null);
    setError("");
    setTtsStatus("");
    setMicStatus("Transcript cleared. Start the microphone when ready.");
  }

  return (
    <>
      <div className="welcome">
        <div>
          <div className="eyebrow">
            ENGLISH, TELUGU & HINDI SPEECH INTERFACE
          </div>

          <h1>Voice Assistant</h1>

          <p>
            Pipeline: Voice Input → Speech-to-Text → Optional Telugu/Hindi to
            English Translation → Existing RoBERTa + LoRA Text Model →
            Reliability Check → Result & Human-Review Warning → Text-to-Speech.
          </p>
        </div>

        <div className="project-tag">
          <span className="status-dot"></span>
          Same Text Stress Model (No Separate Voice Model)
        </div>
      </div>

      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-top">
            <span>Web Speech STT</span>
            <span className="stat-icon">♫</span>
          </div>
          <h2>{sttSupported ? "Supported" : "Unavailable"}</h2>
          <p>Chrome / Edge recommended</p>
        </div>

        <div className="stat-card">
          <div className="stat-top">
            <span>Web Speech TTS</span>
            <span className="stat-icon">🔊</span>
          </div>
          <h2>{ttsSupported ? "Supported" : "Unavailable"}</h2>
          <p>{voices.length} system voices detected</p>
        </div>

        <div className="stat-card">
          <div className="stat-top">
            <span>English TTS Voice</span>
            <span className="stat-icon">EN</span>
          </div>
          <h2>{hasEnglishVoice ? "Available" : "Default"}</h2>
          <p>en-IN / en-US speech output</p>
        </div>

        <div className="stat-card">
          <div className="stat-top">
            <span>Telugu TTS Voice</span>
            <span className="stat-icon">తె</span>
          </div>
          <h2>{hasTeluguVoice ? "Available" : "Not Found"}</h2>
          <p>
            {hasTeluguVoice
              ? "te-IN voice ready"
              : "Depends on OS/Edge voice pack"}
          </p>
        </div>
      </div>

      <div className="panel">
        <h3>Microphone Controls & Language Selection</h3>

        <p className="panel-subtitle">
          Select English, Telugu, or Hindi for speech recognition. Telugu and
          Hindi transcripts require translation into English before
          classification.
        </p>

        <div className="form-grid">
          <div className="field">
            <label>Voice Input Language</label>

            <select
              value={language}
              onChange={(e) => handleLanguageChange(e.target.value)}
              disabled={isListening || translationLoading || loading}
            >
              <option value="en-IN">English (en-IN)</option>
              <option value="te-IN">Telugu — తెలుగు (te-IN)</option>
              <option value="hi-IN">Hindi — हिन्दी (hi-IN)</option>
            </select>
          </div>

          <div className="field">
            <label>Text Stress-Detection Model</label>

            <select
              value={modelType}
              onChange={(e) => setModelType(e.target.value)}
            >
              <option value="personalized_ditto">
                Ditto-LoRA Personalized
              </option>
              <option value="personalized_fedper">
                FedPer-LoRA Personalized
              </option>
              <option value="federated_global">FedAvg Global Model</option>
              <option value="centralized_lora">Centralized Baseline</option>
            </select>
          </div>

          <div className="field">
            <label>Personalized Client (τ = {threshold.toFixed(2)})</label>

            <select
              value={clientId}
              onChange={(e) => setClientId(e.target.value)}
              disabled={
                !["personalized_ditto", "personalized_fedper"].includes(
                  modelType
                )
              }
            >
              {CLIENT_OPTIONS.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="btn-row" style={{ marginBottom: "14px" }}>
          <button
            type="button"
            className="btn-primary"
            onClick={startListening}
            disabled={
              isListening ||
              !sttSupported ||
              translationLoading ||
              loading
            }
          >
            {isListening ? "● Recording..." : "Start Microphone"}
          </button>

          <button
            type="button"
            className="btn-danger"
            onClick={stopListening}
            disabled={!isListening}
          >
            Stop Microphone
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={handleClearTranscript}
	    disabled={translationLoading || loading}
          >
            Clear Transcript
          </button>

          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: "6px",
              fontSize: "12px",
              color: "#4a5a6e",
            }}
          >
            <input
              type="checkbox"
              checked={autoSpeak}
              onChange={(e) => setAutoSpeak(e.target.checked)}
            />
            Read result aloud automatically
          </label>
        </div>

        <div
          style={{
            fontSize: "12px",
            color: "#52657a",
            marginBottom: "10px",
          }}
        >
          <strong>Status:</strong> {micStatus}
        </div>

        <div className="field">
          <label>
            Original Recognized Text (Review or Edit Before Processing)
          </label>

          <textarea
            value={combinedTranscript}
            onChange={(e) => handleTranscriptEdit(e.target.value)}
            disabled={translationLoading || loading}
            placeholder={
              isTelugu
                ? "తెలుగులో మాట్లాడండి లేదా ఇక్కడ టెక్స్ట్ మార్చండి..."
                : isHindi
                ? "हिन्दी में बोलें या यहाँ अपना टेक्स्ट संपादित करें..."
                : "Speak into your microphone or edit the recognized English text here..."
            }
          />
        </div>

        {requiresTranslation && (
          <div className="panel" style={{ marginTop: "16px" }}>
            <h3>Translation to English</h3>

            <div className="notice warning">
              <strong>Privacy and External Processing Notice</strong>
              <p>
                Your {isTelugu ? "Telugu" : "Hindi"} transcript will be sent to
                Google Gemini through your application backend for translation
                into English. Do not proceed if you do not consent to sending
                this text to Google. The original transcript remains visible
                and is not replaced by the translation.
              </p>
            </div>

            <label
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: "8px",
                fontSize: "13px",
                color: "#4a5a6e",
                margin: "12px 0",
              }}
            >
              <input
                type="checkbox"
                checked={translationConsent}
                onChange={(e) => handleConsentChange(e.target.checked)}
                disabled={translationLoading || loading}
              />

              <span>
                I consent to sending my current {isTelugu ? "Telugu" : "Hindi"}{" "}
                transcript to Google Gemini for English translation.
              </span>
            </label>

            <div className="btn-row">
              <button
                type="button"
                className="btn-primary"
                onClick={handleTranslateTranscript}
                disabled={
                  !combinedTranscript ||
                  !translationConsent ||
                  translationLoading ||
                  loading
                }
              >
                {translationLoading
                  ? "Translating with Gemini..."
                  : "Translate Transcript to English"}
              </button>
            </div>

            {translatedText && (
              <>
                <div className="field" style={{ marginTop: "16px" }}>
                  <label>English Translation (Review and Edit)</label>

                  <textarea
                    value={translatedText}
                    onChange={(e) => handleTranslationEdit(e.target.value)}
                    disabled={translationLoading || loading}
                    placeholder="The English translation will appear here..."
                  />
                </div>

                <div className="notice">
                  <strong>Translation Review Required</strong>
                  <p>
                    Check the English translation carefully. Correct any
                    translation errors before approving it. The classifier
                    will receive this English text, not the original
                    Telugu/Hindi transcript.
                  </p>
                </div>

                <label
                  style={{
                    display: "flex",
                    alignItems: "flex-start",
                    gap: "8px",
                    fontSize: "13px",
                    color: "#4a5a6e",
                    margin: "12px 0",
                  }}
                >
                  <input
                    type="checkbox"
                    checked={translationApproved}
                    onChange={(e) => {
                      setTranslationApproved(e.target.checked);
                      setResult(null);
                      setError("");
                    }}
                    disabled={
                      !hasCurrentTranslation ||
                      !translatedText.trim() ||
                      translationLoading ||
                      loading
                    }
                  />

                  <span>
                    I have reviewed the English translation and approve it for
                    stress analysis.
                  </span>
                </label>

                {!hasCurrentTranslation && (
                  <div className="notice warning">
                    <strong>Translation is out of date</strong>
                    <p>
                      The original transcript has changed. Translate it again
                      before proceeding.
                    </p>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        <div className="btn-row" style={{ marginTop: "16px" }}>
          <button
            type="button"
            className="btn-primary"
            onClick={handleAnalyzeTranscript}
            disabled={!canAnalyze || translationLoading}
          >
            {loading
              ? "Analyzing Text..."
              : isEnglish
              ? "Send to Text Stress Model"
              : "Analyze Approved English Translation"}
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => speakResult(result)}
            disabled={!result || !ttsSupported}
          >
            Read Result Aloud ({isTelugu ? "Telugu" : "English"})
          </button>
        </div>

        {ttsStatus && (
          <div
            style={{
              fontSize: "12px",
              color: "#287d75",
              marginTop: "10px",
            }}
          >
            <strong>TTS Output:</strong> {ttsStatus}
          </div>
        )}

        {error && (
          <div className="notice danger">
            <strong>Voice / Translation / Inference Error</strong>
            <p>{error}</p>
          </div>
        )}
      </div>

      <PredictionResultCard result={result} />

      <div className="notice">
        <strong>Browser Compatibility & Research Limitations</strong>

        <p>
          <strong>Speech-to-Text:</strong> Web Speech Recognition works best in
          Google Chrome and Microsoft Edge with an active internet connection.
          Browser support and recognition accuracy vary by language.
        </p>

        <p>
          <strong>Telugu and Hindi translation:</strong> Telugu and Hindi
          transcripts are translated into English using Google Gemini. Review
          the translation before approving it for classification. Translation
          can change or lose linguistic nuance.
        </p>

        <p>
          <strong>Model limitation:</strong> The RoBERTa + LoRA classifier was
          trained on the English Dreaddit dataset. Its confidence calibration
          and reliability thresholds have not been validated for translated
          Telugu or Hindi inputs. Human-review flags should therefore be
          interpreted cautiously for translated text.
        </p>

        <p>
          <strong>Text-to-Speech:</strong> Telugu spoken output depends on
          whether a Telugu voice is installed in the browser or operating
          system. Hindi input currently uses English spoken prediction output.
        </p>
      </div>
    </>
  );
}