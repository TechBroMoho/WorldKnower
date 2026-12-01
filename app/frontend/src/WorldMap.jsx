import React, { useMemo } from "react";
import { geoNaturalEarth1, geoPath } from "d3-geo";
import { feature } from "topojson-client";
import atlas from "world-atlas/countries-110m.json";

const WIDTH = 720;
const HEIGHT = 420;
const PAD = 70;
const MAX_ZOOM = 6;

const ATLAS_NAMES = {
  "United States": "United States of America",
};

const land = feature(atlas, atlas.objects.countries).features;

export default function WorldMap({ predictions }) {
  const view = useMemo(() => {
    const points = { type: "MultiPoint", coordinates: predictions.map((p) => [p.lon, p.lat]) };
    const world = geoNaturalEarth1().fitExtent([[10, 10], [WIDTH - 10, HEIGHT - 10]], { type: "Sphere" });
    const baseScale = world.scale();
    const projection = geoNaturalEarth1().fitExtent([[PAD, PAD], [WIDTH - PAD, HEIGHT - PAD]], points);
    if (projection.scale() > baseScale * MAX_ZOOM) {
      projection.scale(baseScale * MAX_ZOOM);
      projection.center(points.coordinates.reduce((acc, c) => [acc[0] + c[0] / points.coordinates.length, acc[1] + c[1] / points.coordinates.length], [0, 0]));
      projection.translate([WIDTH / 2, HEIGHT / 2]);
    }
    return projection;
  }, [predictions]);

  const path = useMemo(() => geoPath(view), [view]);
  const top = predictions[0];
  const topName = ATLAS_NAMES[top.country] || top.country;

  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      role="img"
      aria-label={`Map with an orange pin on ${top.country} and smaller dots on the other guesses`}
      className="map"
    >
      <rect width={WIDTH} height={HEIGHT} fill="#E3ECF3" />
      {land.map((f) => (
        <path
          key={f.id}
          d={path(f) || ""}
          fill={f.properties.name === topName ? "#FFC9B2" : "#9FB4C6"}
          stroke="#E3ECF3"
          strokeWidth="0.6"
        />
      ))}
      {predictions.slice(1).map((p) => {
        const [x, y] = view([p.lon, p.lat]);
        return <circle key={p.country} cx={x} cy={y} r="5" fill="#0F2233" fillOpacity="0.75" />;
      })}
      {(() => {
        const [x, y] = view([top.lon, top.lat]);
        return (
          <g>
            <circle cx={x} cy={y} r="22" fill="#FF5A1F" fillOpacity="0.25" />
            <circle cx={x} cy={y} r="9" fill="#FF5A1F" stroke="#0F2233" strokeWidth="2" />
            <text x={x} y={y - 16} textAnchor="middle" className="map-label">{top.country}</text>
          </g>
        );
      })()}
    </svg>
  );
}
