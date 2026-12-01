async function readError(response) {
  try {
    const body = await response.json();
    if (body && typeof body.detail === "string") return body.detail;
  } catch (e) {
    return "Something went wrong. Please try again.";
  }
  return "Something went wrong. Please try again.";
}

export async function predict(files) {
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  let response;
  try {
    response = await fetch("/api/predict", { method: "POST", body: form });
  } catch (e) {
    throw new Error("Could not reach the server. Make sure the backend is running.");
  }
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export async function fetchCountries() {
  const response = await fetch("/api/countries");
  if (!response.ok) return [];
  const body = await response.json();
  return body.countries;
}

export async function fetchHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) return null;
    return response.json();
  } catch (e) {
    return null;
  }
}
