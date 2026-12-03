import { useEffect, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
const ALLOWED_EXTENSIONS = [".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac"];

function formatBytes(bytes) {
  if (bytes == null) return "unknown";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function App() {
  const [apiStatus, setApiStatus] = useState("checking");
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const [successMessage, setSuccessMessage] = useState("");
  const [metadata, setMetadata] = useState(null);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE_URL}/api/health`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("API unavailable"))))
      .then((data) => {
        if (active && data.status === "success") {
          setApiStatus("online");
        }
      })
      .catch(() => {
        if (active) setApiStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  const handleFileChange = (event) => {
    setError("");
    setSuccessMessage("");
    setMetadata(null);
    setProgress(0);

    const file = event.target.files?.[0];
    if (!file) {
      setSelectedFile(null);
      return;
    }

    const lowerName = file.name.toLowerCase();
    const hasAllowedExt = ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
    if (!hasAllowedExt) {
      setSelectedFile(null);
      setError(`Unsupported file format. Please select one of: ${ALLOWED_EXTENSIONS.join(", ")}`);
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setError("Selected file is empty (0 bytes).");
      return;
    }

    setSelectedFile(file);
  };

  const handleUpload = () => {
    if (!selectedFile || uploading) return;

    setUploading(true);
    setProgress(0);
    setError("");
    setSuccessMessage("");
    setMetadata(null);

    const formData = new FormData();
    formData.append("file", selectedFile);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/api/audio/upload`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        setProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      setUploading(false);
      try {
        const data = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) {
          setProgress(100);
          setSuccessMessage(data.message || "Audio uploaded successfully.");
          setMetadata(data.metadata || null);
        } else {
          setError(data.detail || `Upload failed with status ${xhr.status}.`);
        }
      } catch {
        setError(`Unexpected response from server (HTTP ${xhr.status}).`);
      }
    };

    xhr.onerror = () => {
      setUploading(false);
      setError("Network error: could not reach the FastAPI backend.");
    };

    xhr.send(formData);
  };

  return (
    <main className="container">
      <header className="header">
        <div>
          <h1>SonicLens</h1>
          <p className="subtitle">Spatial Audio Intelligence — Phase 2 Audio Upload</p>
        </div>
        <span className={`badge badge-${apiStatus}`}>
          API: {apiStatus === "checking" ? "Checking..." : apiStatus === "online" ? "Online" : "Offline"}
        </span>
      </header>

      <section className="card">
        <h2>Upload Audio Recording</h2>
        <p className="hint">
          Supports mono (CLAP) and multichannel spatial audio (SELD). Accepted: {ALLOWED_EXTENSIONS.join(", ")}
        </p>

        <div className="upload-controls">
          <input
            type="file"
            accept={ALLOWED_EXTENSIONS.join(",")}
            onChange={handleFileChange}
            disabled={uploading}
          />
          <button type="button" onClick={handleUpload} disabled={!selectedFile || uploading}>
            {uploading ? "Uploading..." : "Upload Audio"}
          </button>
        </div>

        {selectedFile && (
          <div className="file-info">
            <strong>Selected file:</strong> {selectedFile.name} ({formatBytes(selectedFile.size)})
          </div>
        )}

        {uploading && (
          <div className="progress-wrap">
            <div className="progress-bar" style={{ width: `${progress}%` }} />
            <span>{progress}%</span>
          </div>
        )}

        {error && <div className="alert alert-error">{error}</div>}
        {successMessage && <div className="alert alert-success">{successMessage}</div>}
      </section>

      {metadata && (
        <section className="card">
          <h2>Uploaded Audio Metadata</h2>
          <table className="meta-table">
            <tbody>
              <tr><th>Audio ID</th><td><code>{metadata.audio_id}</code></td></tr>
              <tr><th>Filename</th><td>{metadata.original_filename}</td></tr>
              <tr><th>Format</th><td>{metadata.file_format?.toUpperCase()}</td></tr>
              <tr><th>File Size</th><td>{formatBytes(metadata.file_size_bytes)}</td></tr>
              <tr><th>Sample Rate</th><td>{metadata.sample_rate ? `${metadata.sample_rate} Hz` : "Not inspected"}</td></tr>
              <tr><th>Channels</th><td>{metadata.channels ?? "Not inspected"}</td></tr>
              <tr><th>Multichannel (SELD Ready)</th><td>{metadata.is_multichannel == null ? "Unknown" : metadata.is_multichannel ? "Yes" : "No (Mono)"}</td></tr>
              <tr><th>Duration</th><td>{metadata.duration != null ? `${metadata.duration} s` : "Not inspected"}</td></tr>
              <tr><th>Uploaded At</th><td>{metadata.uploaded_at}</td></tr>
            </tbody>
          </table>
        </section>
      )}
    </main>
  );
}
