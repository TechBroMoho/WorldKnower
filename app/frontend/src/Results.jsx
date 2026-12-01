import React from "react";
import WorldMap from "./WorldMap.jsx";

const CONFIDENCE_TEXT = { high: "High confidence", medium: "Medium confidence", low: "Low confidence" };

function advice(result) {
  const second = result.predictions[1];
  if (result.confidence === "high") return "The model is fairly sure about this one.";
  return `${second.country} is close behind, so treat this as a good guess and not a certainty.`;
}

function agreementText(result) {
  if (result.photo_count < 2) return null;
  if (result.agreement === result.photo_count) return `All ${result.photo_count} photos point to ${result.top_country}.`;
  if (result.agreement === 0) return `No single photo picked ${result.top_country}, so this guess comes from combining them.`;
  return `${result.agreement} of ${result.photo_count} photos pick ${result.top_country} on their own.`;
}

function percent(p) {
  return `${Math.round(p * 100)}%`;
}

export default function Results({ result, photos, onReset }) {
  const top = result.predictions[0];
  const accuracy = result.val_accuracy ? Math.round(result.val_accuracy) : null;

  return (
    <main className="results">
      <button className="back" onClick={onReset}>
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M19 12H5M11 6l-6 6 6 6" />
        </svg>
        <span>Try another image</span>
      </button>

      <div className="results-grid">
        <section className="card photo-card">
          <ul className={result.photo_count === 1 ? "thumbs single" : "thumbs"}>
            {photos.map((photo, i) => (
              <li key={photo.url}>
                <img src={photo.url} alt={`Photo ${i + 1}`} />
                {result.photo_count > 1 && (
                  <p className="thumb-guess">{result.photos[i].top_country} {percent(result.photos[i].probability)}</p>
                )}
              </li>
            ))}
          </ul>
          {result.photo_count === 1 && <p className="file-name">{photos[0].file.name || "pasted image"}</p>}
        </section>

        <section className="card answer-card">
          <div className="answer-top">
            <p className="eyebrow">Most likely</p>
            {result.demo && <span className="demo-chip">Demo output</span>}
          </div>
          <h1 className="answer">{top.country}</h1>
          <div className="answer-meta">
            <span className="confident">{percent(top.probability)} confident</span>
            <span className="conf-chip">{CONFIDENCE_TEXT[result.confidence]}</span>
          </div>
          <p className="muted">{advice(result)}</p>
          {agreementText(result) && <p className="agreement">{agreementText(result)}</p>}
        </section>

        <section className="card guesses-card">
          <h2>Top 5 guesses</h2>
          <ol className="bars">
            {result.predictions.map((p, i) => (
              <li key={p.country}>
                <span className="rank">{i + 1}</span>
                <span className="name">{p.country}</span>
                <div className="track" aria-hidden="true">
                  <div className={i === 0 ? "fill top" : "fill"} style={{ width: `${Math.max(p.probability * 100, 1)}%` }} />
                </div>
                <span className="pct">{percent(p.probability)}</span>
              </li>
            ))}
          </ol>
        </section>

        <section className="card map-card">
          <h2>Where the model thinks it is</h2>
          <WorldMap predictions={result.predictions} />
          <div className="legend">
            <span><i className="dot top" />Top guess</span>
            <span><i className="dot" />Other guesses</span>
          </div>
        </section>

        <section className="note-card">
          <h2>How to read this</h2>
          <p>The percentages show how sure the model is, not what is true. It only knows {result.known_countries || 40} countries, so a photo from anywhere else gets matched to the closest one.</p>
          {result.photo_count > 1 && <p>With several photos, each one gets its own guess and the guesses are averaged, with clearer photos counting for more. Views that show signs or buildings help most, and a photo of sky or a wall adds little.</p>}
          {accuracy && <p>On single images it has not seen, its first guess is right about {accuracy}% of the time.</p>}
        </section>
      </div>

      <button className="primary wide" onClick={onReset}>Try another image</button>
    </main>
  );
}
