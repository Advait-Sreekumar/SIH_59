// EPSG:3031 Antarctic Polar Stereographic — direct WGS84 implementation.
//
// We deliberately do NOT vendor a multi-MB map library or fetch online tiles: the
// display is a single azimuthal projection centred on the South Pole, which is a
// ~30-line closed-form transform. Implementing it directly keeps the whole demo
// offline and the bundle tiny, and every layer (risk grid, coastline, bergs,
// routes) shares this one transform so the geometry is internally consistent.
// True-scale latitude 71 S, central meridian 0, WGS84 ellipsoid (matches EPSG:3031).
"use strict";

const PROJ = (() => {
  const a = 6378137.0;                 // WGS84 semi-major axis (m)
  const e = 0.081819190842621;         // WGS84 first eccentricity
  const SLAT = 71.0 * Math.PI / 180;   // standard (true-scale) parallel, 71 S
  const D2R = Math.PI / 180;

  function tOf(lat) {                   // lat is positive magnitude of southern lat (rad)
    const s = e * Math.sin(lat);
    return Math.tan(Math.PI / 4 - lat / 2) / Math.pow((1 - s) / (1 + s), e / 2);
  }
  const tc = tOf(SLAT);
  const mc = Math.cos(SLAT) / Math.sqrt(1 - e * e * Math.sin(SLAT) * Math.sin(SLAT));

  // (lat,lon) in degrees (lat negative, Antarctica) -> projected metres {x,y}.
  function forward(latDeg, lonDeg) {
    const lat = -latDeg * D2R;          // use positive southern magnitude
    const lon = lonDeg * D2R;
    const rho = a * mc * tOf(lat) / tc;
    return { x: rho * Math.sin(lon), y: rho * Math.cos(lon) };
  }

  return { forward };
})();
