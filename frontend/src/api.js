const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'


export async function fetchTopPopular(per_genre = 5) {
  const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'
  const resp = await fetch(`${API_URL}/top_popular?per_genre=${per_genre}`)
  if (!resp.ok) throw new Error('no top list')
  const j = await resp.json()
  // j.genres = [{genre, movies:[{movieId,title,genres,pop_score}]}]
  return j.genres
}

 
export async function getRecommendations(selectedItems, selectedGenres=[]) {
  // selectedItems: [{movieId, rating}]
  const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'
  const resp = await fetch(`${API_URL}/recommend?k=12`, {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ items: selectedItems, genres: selectedGenres })
  })
  if (!resp.ok) throw new Error('recommendation failed')
  return resp.json()
}
