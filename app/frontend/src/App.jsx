import React, { useCallback, useEffect, useRef, useState } from "react";
import Results from "./Results.jsx";
import { fetchCountries, fetchHealth, predict } from "./api.js";

const ACCEPT = "image/png,image/jpeg,image/webp";
const MAX_PHOTOS = 8;

function Header() {
  return (
    <header className="site-header">
      <a className="brand" href="/">
        <svg width="28" height="28" viewBox="0 0 28 28" fill="none" stroke="#0F2233" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
          <circle cx="14" cy="14" r="11" />
          <path d="M3 14h22M14 3c4 4 4 18 0 22M14 3c-4 4-4 18 0 22" />
        </svg>
        <span>WorldKnower</span>
      </a>
    </header>
  );
}

function Upload({ photos, onAdd, onRemove, onGuess, busy, error, countries, health }) {
  const input = useRef(null);
  const [over, setOver] = useState(false);
  const full = photos.length >= MAX_PHOTOS;

  useEffect(() => {
    const onPaste = (event) => {
      const files = [...(event.clipboardData?.items || [])]
        .filter((item) => item.type.startsWith("image/"))
        .map((item) => item.getAsFile());
      if (files.length) onAdd(files);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [onAdd]);

  return (
    <main>
      <section className="hero">
        <h1>Where in the world was this taken?</h1>
        <p className="lead">Drop in street level photos and WorldKnower guesses the country, with how sure it is. Add several views from the same spot to sharpen the guess.</p>
        {health && health.demo && <p className="demo-banner">Demo mode. No trained model was found, so guesses are placeholders.</p>}
        <div
          className={over ? "dropzone over" : "dropzone"}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); onAdd([...e.dataTransfer.files]); }}
        >
          <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#0F2233" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <rect x="3" y="4" width="18" height="16" rx="3" />
            <circle cx="9" cy="10" r="1.6" />
            <path d="M21 16l-5-5-8 9" />
          </svg>
          <p className="drop-title">{busy ? "Looking at your photos" : "Drag photos here"}</p>
          <p className="muted">or paste from your clipboard. PNG, JPG or WebP up to 10 MB each, {MAX_PHOTOS} photos at most.</p>

          {photos.length > 0 && (
            <ul className="tray" aria-label="Photos to guess from">
              {photos.map((photo, i) => (
                <li key={photo.url}>
                  <img src={photo.url} alt={`Photo ${i + 1}`} />
                  <button className="remove" aria-label={`Remove photo ${i + 1}`} disabled={busy} onClick={() => onRemove(i)}>
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
                  </button>
                </li>
              ))}
            </ul>
          )}

          <div className="actions">
            <button className={photos.length ? "secondary" : "primary"} disabled={busy || full} onClick={() => input.current.click()}>
              {photos.length ? "Add more photos" : "Choose photos"}
            </button>
            {photos.length > 0 && (
              <button className="primary" disabled={busy} onClick={onGuess}>
                {busy ? "Working" : photos.length === 1 ? "Guess the country" : `Guess from ${photos.length} photos`}
              </button>
            )}
          </div>
          <input ref={input} type="file" accept={ACCEPT} multiple hidden onChange={(e) => { onAdd([...e.target.files]); e.target.value = ""; }} />
        </div>
        {error && <p className="error" role="alert">{error}</p>}
      </section>

      <section className="how">
        <h2>How it works</h2>
        <ol>
          <li><b>1</b><span>Add one photo, or several views from the same spot</span></li>
          <li><b>2</b><span>A neural network studies roads, signs, plants and buildings in each one</span></li>
          <li><b>3</b><span>The views are combined into top five guesses on a map</span></li>
        </ol>
      </section>

      {countries.length > 0 && (
        <section className="chips-section">
          <h2>The {countries.length} countries it knows</h2>
          <ul className="chips">
            {countries.map((c) => <li key={c.country}>{c.country}</li>)}
          </ul>
        </section>
      )}
    </main>
  );
}

export default function App() {
  const [photos, setPhotos] = useState([]);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [countries, setCountries] = useState([]);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    fetchCountries().then(setCountries);
    fetchHealth().then(setHealth);
  }, []);

  const onAdd = useCallback((files) => {
    const images = files.filter((file) => file && file.type.startsWith("image/"));
    if (images.length < files.length) setError("Only image files can be used.");
    else setError("");
    setPhotos((current) => {
      const room = MAX_PHOTOS - current.length;
      if (images.length > room) setError(`Please use at most ${MAX_PHOTOS} photos.`);
      const added = images.slice(0, Math.max(room, 0)).map((file) => ({ file, url: URL.createObjectURL(file) }));
      return [...current, ...added];
    });
  }, []);

  const onRemove = useCallback((index) => {
    setPhotos((current) => {
      URL.revokeObjectURL(current[index].url);
      return current.filter((_, i) => i !== index);
    });
  }, []);

  const onGuess = useCallback(async () => {
    if (busy || photos.length === 0) return;
    setBusy(true);
    setError("");
    try {
      const data = await predict(photos.map((photo) => photo.file));
      setResult({ ...data, known_countries: countries.length || undefined });
      window.scrollTo({ top: 0 });
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }, [busy, photos, countries.length]);

  const reset = useCallback(() => {
    photos.forEach((photo) => URL.revokeObjectURL(photo.url));
    setPhotos([]);
    setResult(null);
    setError("");
  }, [photos]);

  return (
    <div className="page">
      <Header />
      {result ? (
        <Results result={result} photos={photos} onReset={reset} />
      ) : (
        <Upload photos={photos} onAdd={onAdd} onRemove={onRemove} onGuess={onGuess} busy={busy} error={error} countries={countries} health={health} />
      )}
      <footer className="site-footer">
        <p>WorldKnower is a Data 198 class project. It is a model, so it can be wrong.</p>
      </footer>
    </div>
  );
}
