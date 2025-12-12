import React from 'react'


export default function Results({ recs = [] }) {
    if (!recs || recs.length === 0) return <div className="card">No recommendations yet — pick some movies!</div>


    return (
        <div className="card">
        <h2>Recommended for you</h2>
        <ul className="results-list">
        {recs.map(r => (
        <li key={r.movieId} className="result-item">
        <div className="title">{r.title}</div>
        <div className="meta">score: {r.score?.toFixed(3)} • boost: {r.boost_confidence?.toFixed(2)}</div>
        </li>
        ))}
        </ul>
        </div>
    )
}