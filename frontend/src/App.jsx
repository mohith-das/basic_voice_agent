import { useEffect, useMemo, useRef, useState } from 'react'

const API_BASE = import.meta.env.VITE_JETSON_API || 'http://127.0.0.1:8000'
const TIMESLICE_MS = 4000

function b64ToBlob(base64, mimeType = 'audio/wav') {
  const binary = atob(base64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i)
  }
  return new Blob([bytes], { type: mimeType })
}

function playB64Audio(b64) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(b64ToBlob(b64, 'audio/wav'))
    const player = new Audio(url)
    player.onended = () => {
      URL.revokeObjectURL(url)
      resolve()
    }
    player.onerror = () => {
      URL.revokeObjectURL(url)
      reject(new Error('Audio playback failed'))
    }
    player.play().catch(reject)
  })
}

export default function App() {
  const [modes, setModes] = useState([])
  const [wakeWord, setWakeWord] = useState('')
  const [selectedMode, setSelectedMode] = useState('clinical')
  const [sessionId, setSessionId] = useState(null)
  const [isRecording, setIsRecording] = useState(false)
  const [isProcessing, setIsProcessing] = useState(false)
  const [liveTranscript, setLiveTranscript] = useState('')
  const [replyText, setReplyText] = useState('')
  const [askText, setAskText] = useState('')
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [labels, setLabels] = useState({})
  const [error, setError] = useState('')

  const mediaRecorderRef = useRef(null)
  const streamRef = useRef(null)
  const queueRef = useRef([])
  const sendingRef = useRef(false)
  const sessionIdRef = useRef(null)

  const currentMode = useMemo(
    () => modes.find((m) => m.key === selectedMode),
    [modes, selectedMode],
  )

  useEffect(() => {
    fetch(`${API_BASE}/api/modes`)
      .then((r) => r.json())
      .then((d) => {
        setModes(d.modes || [])
        setWakeWord(d.wake_word || '')
        if (d.default) setSelectedMode(d.default)
      })
      .catch(() => {})
    refreshHistory()
  }, [])

  const refreshHistory = () => {
    fetch(`${API_BASE}/api/sessions`)
      .then((r) => r.json())
      .then((d) => setHistory(d.sessions || []))
      .catch(() => {})
  }

  // Send queued chunks one at a time so the backend appends them in order.
  const processQueue = async () => {
    if (sendingRef.current) return
    sendingRef.current = true
    while (queueRef.current.length > 0) {
      const blob = queueRef.current.shift()
      const id = sessionIdRef.current
      if (!id) break
      try {
        const formData = new FormData()
        formData.append('audio', blob, 'chunk.webm')
        const res = await fetch(`${API_BASE}/api/sessions/${id}/chunk`, {
          method: 'POST',
          body: formData,
        })
        const data = await res.json()
        if (!res.ok) throw new Error(data.detail || 'Chunk failed')
        if (data.live_transcript) setLiveTranscript(data.live_transcript)
        if (data.reply) {
          setReplyText(`(${data.reply.trigger}) ${data.reply.reply_text}`)
          if (data.reply.reply_audio_wav_b64) {
            await playB64Audio(data.reply.reply_audio_wav_b64).catch(() => {})
          }
        }
      } catch (err) {
        setError(`Chunk error: ${err.message}`)
      }
    }
    sendingRef.current = false
  }

  const startSession = async () => {
    setError('')
    setLiveTranscript('')
    setReplyText('')
    setResult(null)
    try {
      const res = await fetch(`${API_BASE}/api/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: selectedMode }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Could not start session')
      setSessionId(data.session_id)
      sessionIdRef.current = data.session_id

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      })
      streamRef.current = stream
      const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' })
      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          queueRef.current.push(event.data)
          processQueue()
        }
      }
      mediaRecorderRef.current = recorder
      recorder.start(TIMESLICE_MS)
      setIsRecording(true)
    } catch (err) {
      setError(`Could not start: ${err.message}`)
    }
  }

  const stopSession = async () => {
    const id = sessionIdRef.current
    if (!id) return
    setIsRecording(false)
    setIsProcessing(true)

    // Flush the recorder and wait for the last chunks to upload.
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.requestData()
      mediaRecorderRef.current.stop()
    }
    if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop())
    await new Promise((r) => setTimeout(r, 300))
    while (sendingRef.current || queueRef.current.length > 0) {
      await new Promise((r) => setTimeout(r, 150))
    }

    try {
      const res = await fetch(`${API_BASE}/api/sessions/${id}/stop`, { method: 'POST' })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Stop failed')
      showResult(data)
      refreshHistory()
    } catch (err) {
      setError(`Stop error: ${err.message}`)
    } finally {
      setIsProcessing(false)
      setSessionId(null)
      sessionIdRef.current = null
    }
  }

  const showResult = (data) => {
    setResult(data)
    const initial = {}
    ;(data.segments || []).forEach((s) => {
      if (s.speaker && !(s.speaker in initial)) initial[s.speaker] = s.role || s.speaker
    })
    setLabels(initial)
  }

  const sendAsk = async () => {
    const id = sessionIdRef.current || (result && result.id)
    if (!id) return
    setError('')
    try {
      const res = await fetch(`${API_BASE}/api/sessions/${id}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: askText }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Ask failed')
      setReplyText(`(assistant) ${data.reply_text}`)
      setAskText('')
      if (data.reply_audio_wav_b64) await playB64Audio(data.reply_audio_wav_b64).catch(() => {})
    } catch (err) {
      setError(`Ask error: ${err.message}`)
    }
  }

  const applyLabels = async () => {
    if (!result) return
    try {
      const res = await fetch(`${API_BASE}/api/sessions/${result.id}/relabel`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ speaker_map: labels }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Relabel failed')
      showResult(data)
    } catch (err) {
      setError(`Relabel error: ${err.message}`)
    }
  }

  const openSession = async (id) => {
    setError('')
    try {
      const res = await fetch(`${API_BASE}/api/sessions/${id}`)
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Load failed')
      setLiveTranscript('')
      showResult(data)
    } catch (err) {
      setError(`Load error: ${err.message}`)
    }
  }

  const speakers = result ? Object.keys(labels) : []

  return (
    <main className="container">
      <h1>Clinical Voice Scribe</h1>
      <p className="subtitle">Diarized transcript · clinical notes · optional assistant</p>

      <section className="panel controls">
        <label>
          Mode:&nbsp;
          <select
            value={selectedMode}
            onChange={(e) => setSelectedMode(e.target.value)}
            disabled={isRecording || isProcessing}
          >
            {modes.map((m) => (
              <option key={m.key} value={m.key}>{m.label}</option>
            ))}
          </select>
        </label>
        {currentMode ? <p className="hint">{currentMode.description}</p> : null}

        {!isRecording ? (
          <button type="button" className="record-btn" onClick={startSession} disabled={isProcessing}>
            {isProcessing ? 'Processing…' : 'Start Session'}
          </button>
        ) : (
          <button type="button" className="record-btn stop" onClick={stopSession}>
            Stop & Process
          </button>
        )}
        {isRecording ? <span className="rec-dot">● recording</span> : null}
      </section>

      {error ? <p className="error">{error}</p> : null}

      {(isRecording || liveTranscript) && (
        <section className="panel">
          <h2>Live transcript</h2>
          <p className="transcript">{liveTranscript || '…'}</p>
          {currentMode && currentMode.llm_mode === 'silent' ? (
            <p className="hint">
              Assistant is silent. Say “{wakeWord}” or use Ask Assistant below.
            </p>
          ) : null}
        </section>
      )}

      {(isRecording || result) && (
        <section className="panel">
          <h2>Ask Assistant</h2>
          <div className="ask-row">
            <input
              type="text"
              value={askText}
              placeholder="Type a question for the assistant…"
              onChange={(e) => setAskText(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && sendAsk()}
            />
            <button type="button" onClick={sendAsk}>Ask</button>
          </div>
          {replyText ? <p className="reply">{replyText}</p> : null}
        </section>
      )}

      {result && (
        <section className="panel result">
          <h2>{result.title || `Session (${result.mode})`}</h2>
          <p className="hint">Status: {result.status}</p>

          {result.recording_path ? (
            <audio controls src={`${API_BASE}/api/sessions/${result.id}/recording`} />
          ) : null}

          {speakers.length > 0 && (
            <div className="relabel">
              <h3>Speaker labels</h3>
              {speakers.map((sp) => (
                <label key={sp} className="relabel-row">
                  <span>{sp}</span>
                  <input
                    type="text"
                    value={labels[sp]}
                    onChange={(e) => setLabels({ ...labels, [sp]: e.target.value })}
                  />
                </label>
              ))}
              <button type="button" onClick={applyLabels}>Apply labels & regenerate</button>
            </div>
          )}

          <h3>Transcript</h3>
          <div className="diarized">
            {(result.segments || []).map((s, i) => (
              <p key={i} className="seg">
                <span className="speaker">{s.role || s.speaker || 'Speaker'}:</span> {s.text}
              </p>
            ))}
          </div>

          {result.notes ? (
            <>
              <h3>Notes</h3>
              <pre className="notes">{result.notes}</pre>
            </>
          ) : null}

          {result.summary ? (
            <>
              <h3>Summary</h3>
              <pre className="notes">{result.summary}</pre>
            </>
          ) : null}
        </section>
      )}

      <section className="panel">
        <div className="history-head">
          <h2>History</h2>
          <button type="button" className="link" onClick={refreshHistory}>Refresh</button>
        </div>
        {history.length === 0 ? (
          <p className="hint">No saved sessions yet.</p>
        ) : (
          <ul className="history">
            {history.map((s) => (
              <li key={s.id}>
                <button type="button" className="link" onClick={() => openSession(s.id)}>
                  {s.title || s.mode} · {s.status} · {new Date(s.created_at * 1000).toLocaleString()}
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <p className="api">API: {API_BASE}</p>
    </main>
  )
}
