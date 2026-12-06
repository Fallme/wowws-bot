const {test} = require("node:test");
const assert = require("node:assert/strict");
const {renderMinimapTelemetry} = require("../frontend/minimap.js");
const {createPreparationTracker} = require("../frontend/preparation.js");

test("separate fixed terrain, provisional circles and the confirmed navigation objective", () => {
  const nodes = new Map();
  const node = tag => ({tag,style:{setProperty(){}},attrs:{},children:[],writes:0,
    setAttribute(k,v){this.attrs[k]=v},replaceChildren(...children){this.children=children;this.writes++}});
  global.document={createElement:node,createElementNS:(ns,tag)=>({...node(tag),ns}),
    querySelector(id){if(!nodes.has(id))nodes.set(id,node(id));return nodes.get(id)}};
  try {
    const zones=["A","B","C"].map((label,i)=>({label,position:[.2+.3*i,.5],radius:.07,confirmed:i!==1}));
    const data={capture_zones:zones,capture_zone_center:[.5,.5],
      minimap_trail:[[.2,.3],[.22,.31],null,[.8,.8],[.82,.8]],
      minimap_islands:[{points:[[.1,.1],[.13,.2],[.17,.12]]}]};
    renderMinimapTelemetry(data);
    const land=nodes.get("#mapIslands"),markers=nodes.get("#mapZones");
    assert.equal(land.children[0].ns,"http://www.w3.org/2000/svg");
    assert.equal(land.children[0].attrs.points,"100.00,100.00 130.00,200.00 170.00,120.00");
    assert.deepEqual(markers.children.map(n=>n.textContent),["A","B","C"]);
    assert.match(markers.children[1].className,/provisional/);
    assert.equal(nodes.get("#mapObjective").hidden,true);
    assert.match(nodes.get("#mapTrailLine").attrs.d,/M20\.00,30\.00 L22\.00,31\.00 +M80\.00,80\.00 L82\.00,80\.00/);
    zones[1].confirmed=true;
    renderMinimapTelemetry(data);
    assert.equal(land.writes,1);
    assert.equal(nodes.get("#mapObjective").hidden,false);
    renderMinimapTelemetry({});
    assert.equal(land.children.length,0);
  } finally {delete global.document}
});

test("polls alone don't fake progress in the preparation banner", () => {
  const read=createPreparationTracker(), s={running:true,state:"preparing",run_id:"local",log:["ready"]};
  assert.equal(read(s,100).quiet,false);
  assert.equal(read(s,131).quiet,true);
  assert.equal(read({...s,log:["ready","next"]},132).quiet,false);
  assert.equal(read({...s,paused_by_user:true},133),null);
});
