// src/components/OnboardForm.jsx
import React, { useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

export default function OnboardForm() {
  const [genres, setGenres] = useState([]);
  const [selectedGenre, setSelectedGenre] = useState("");
  const [movies, setMovies] = useState([]);
  const [selected, setSelected] = useState(new Set());
  const [error, setError] = useState(null);
  const [recommendations, setRecommendations] = useState([]);
  const [loadingMovies, setLoadingMovies] = useState(false);
  const [loadingRec, setLoadingRec] = useState(false);

  // Fetch genres once
  useEffect(() => {
    const loadGenres = async () => {
      try {
        setError(null);
        const res = await fetch(`${API_BASE}/genres`);
        if (!res.ok) throw new Error(`Status ${res.status}`);
        const data = await res.json();
        const list = data.genres || data;
        if (!Array.isArray(list)) throw new Error("Genres not array");
        setGenres(list);
        if (list.length) setSelectedGenre(list[0]);
      } catch (err) {
        console.error("Error loading genres:", err);
        setError("Could not load genres from backend.");
      }
    };
    loadGenres();
  }, []);

  // Fetch movies whenever selectedGenre changes
  useEffect(() => {
    if (!selectedGenre) return;
    const fetchMoviesForGenre = async (genre) => {
      setLoadingMovies(true);
      setError(null);
      setSelected(new Set());
      setRecommendations([]);
      try {
        const res = await fetch(
          `${API_BASE}/popular?genre=${encodeURIComponent(genre)}&n=10`
        );
        if (!res.ok) throw new Error(`Status ${res.status}`);
        const data = await res.json();
        setMovies(data.movies || []);
      } catch (err) {
        console.error("Error loading movies:", err);
        setMovies([]);
        setError("Could not load movies for this genre.");
      } finally {
        setLoadingMovies(false);
      }
    };
    fetchMoviesForGenre(selectedGenre);
  }, [selectedGenre]);

  const toggleSelect = (movieId) => {
    const next = new Set(selected);
    if (next.has(movieId)) {
      next.delete(movieId);
    } else {
      if (next.size >= 5) return;
      next.add(movieId);
    }
    setSelected(next);
  };

  const submitFavorites = async () => {
    setError(null);
    setRecommendations([]);
    if (selected.size !== 5) {
      setError("Please select exactly 5 favourite movies.");
      return;
    }
    setLoadingRec(true);
    try {
      const payload = { liked: Array.from(selected), k: 10, genre: selectedGenre, };
      const res = await fetch(`${API_BASE}/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Status ${res.status}`);
      }
      const data = await res.json();
      setRecommendations(data.recommendations || []);
    } catch (err) {
      console.error("Error getting recommendations:", err);
      setError("Failed to get recommendations.");
    } finally {
      setLoadingRec(false);
    }
  };

  const isSubmitDisabled = loadingRec || loadingMovies || selected.size !== 5;

  return (
    <div className="page-root">
      <div className="card">
        <header className="card-header">
          <h1 className="card-title">Movie Onboarding</h1>
          <p className="card-subtitle">
            Choose a genre, pick <strong>5 favourites</strong>, and we’ll
            recommend movies for you.
          </p>
        </header>

        <section className="section">
          <label className="label" htmlFor="genreSelect">
            Genre
          </label>
          <select
            id="genreSelect"
            className="select"
            value={selectedGenre}
            onChange={(e) => setSelectedGenre(e.target.value)}
          >
            {genres.map((g) => (
              <option key={g} value={g}>
                {g}
              </option>
            ))}
          </select>
        </section>

        <section className="section">
          <div className="section-header">
            <h2 className="section-title">Popular movies</h2>
            <span className="chip">
              Selected {selected.size} / 5
            </span>
          </div>
          <p className="section-description">
            Click to mark your favourites. You can pick up to 5.
          </p>

          {loadingMovies ? (
            <div className="placeholder">Loading movies…</div>
          ) : movies.length === 0 ? (
            <div className="placeholder">No movies found for this genre.</div>
          ) : (
            <div className="movies-grid">
              {movies.map((m) => {
                const isSelected = selected.has(m.movieId);
                return (
                  <button
                    key={m.movieId}
                    type="button"
                    className={
                      "movie-pill" + (isSelected ? " movie-pill--selected" : "")
                    }
                    onClick={() => toggleSelect(m.movieId)}
                  >
                    <div className="movie-title">{m.title}</div>
                    <div className="movie-meta">
                      <span className="movie-genres">{m.genres}</span>
                      <span className="movie-count">
                        {m.rating_count} ratings
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        <section className="section section-submit">
          <button
            type="button"
            className={
              "primary-button" + (isSubmitDisabled ? " primary-button--disabled" : "")
            }
            onClick={submitFavorites}
            disabled={isSubmitDisabled}
          >
            {loadingRec ? "Getting recommendations…" : "Submit my 5 favourites"}
          </button>
          <div className="hint">
            You must select exactly 5 titles to continue.
          </div>
        </section>

        {error && (
          <div className="section">
            <div className="error-banner">{error}</div>
          </div>
        )}

        {recommendations.length > 0 && (
          <section className="section">
            <h2 className="section-title">Recommended for you</h2>
            <ol className="recommendations-list">
              {recommendations.map((r) => (
                <li key={r.movieId} className="recommendation-item">
                  <div className="rec-main">
                    {r.title ? r.title : `Movie ${r.movieId}`}
                  </div>
                  <div className="rec-meta">
                    <span>ID: {r.movieId}</span>
                    {typeof r.score === "number" && (
                      <span>Score: {r.score.toFixed(3)}</span>
                    )}
                  </div>
                </li>
              ))}
            </ol>
          </section>
        )}
      </div>
    </div>
  );
}
