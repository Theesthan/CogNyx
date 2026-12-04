// Deploy-time setting. Empty means "same origin as this page".
// The dashboard sends the operator's API key to this base URL, so it is NOT read from the
// page URL: a crafted link must not be able to point the key at another host.
export const API_BASE = "";
