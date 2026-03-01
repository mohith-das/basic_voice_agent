import { useMemo, useRef, useState } from 'react'

const API_BASE = import.meta.env.VITE_JETSON_API || 'http://127.0.0.1:8000'

function b64ToBlob(base64, mimeType = 'audio/wav') {
  const binary = atob(base64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i)
  }
  return new Blob([bytes], { type: mimeType })
}

export default function App() {
  const [isRecording, setIsRecording] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [isPlaying, setIsPlaying] = useState(false)
  const [transcript, setTranscript] = useState('')
  const [replyText, setReplyText] = useState('')
  const [error, setError] = useState('')
  const mediaRecorderRef = useRef(null)
  const chunksRef = useRef([])

  const buttonLabel = useMemo(() => {
    if (isPlaying) return 'Playing reply...'
    if (isLoading) return 'Processing...'
    return isRecording ? 'Stop & Send' : 'Start Recording'
  }, [isLoading, isPlaying, isRecording])

  const startRecording = async () => {
    setError('')
    setTranscript('')
    setReplyText('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      })
      const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' })
      chunksRef.current = []

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          chunksRef.current.push(event.data)
        }
      }

      recorder.onstop = async () => {
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' })
        stream.getTracks().forEach((track) => track.stop())
        await sendAudio(blob)
      }

      mediaRecorderRef.current = recorder
      recorder.start()
      setIsRecording(true)
    } catch (err) {
      setError(`Microphone access failed: ${err.message}`)
    }
  }

  const stopRecording = () => {
    if (!mediaRecorderRef.current) return
    mediaRecorderRef.current.stop()
    setIsRecording(false)
  }

  const onRecordClick = async () => {
    if (isLoading) return
    if (isRecording) {
      stopRecording()
    } else {
      await startRecording()
    }
  }

  const sendAudio = async (blob) => {
    setIsLoading(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('audio', blob, 'mic.webm')

      const response = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Request failed')
      }

      setTranscript(data.transcript || '')
      setReplyText(data.reply_text || '')

      if (data.reply_audio_wav_b64) {
        const replyBlob = b64ToBlob(data.reply_audio_wav_b64, 'audio/wav')
        const audioUrl = URL.createObjectURL(replyBlob)
        const player = new Audio(audioUrl)
        setIsPlaying(true)

        await new Promise((resolve, reject) => {
          player.onended = resolve
          player.onerror = () => reject(new Error('Audio playback failed'))
          player.play().catch(reject)
        })

        URL.revokeObjectURL(audioUrl)
      }
    } catch (err) {
      setError(`Backend error: ${err.message}`)
    } finally {
      setIsPlaying(false)
      setIsLoading(false)
    }
  }

  return (
    <main className="container">
      <h1>Jetson Voice Agent</h1>
      <p className="subtitle">Mic - ASR - Ollama - TTS</p>

      <button type="button" onClick={onRecordClick} disabled={isLoading || isPlaying} className="record-btn">
        {buttonLabel}
      </button>

      {error ? <p className="error">{error}</p> : null}

      <section className="panel">
        <h2>Transcript</h2>
        <p>{transcript || '...'}</p>
      </section>

      <section className="panel">
        <h2>Reply</h2>
        <p>{replyText || '...'}</p>
      </section>

      <p className="api">API: {API_BASE}</p>
    </main>
  )
}
