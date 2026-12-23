// ============================================================
// 3D DRILL FIGURES — a jointed "clay" mannequin built from capsules.
// Same idea as the 2D figure: each pose is a few numbers (spine tilt, hip and
// shoulder turn, hand position and club direction in the chest's frame...);
// joints are computed from them every frame and limbs are placed between
// joints. One WebGL renderer draws every visible drill and copies the frame
// into that drill's own canvas, so 13 drills never need 13 GPU contexts.
//
// World: metres, Y up. Golfer faces +Z (the ball), target is +X.
// Face-on camera sits at +Z looking back at the chest (target = screen right);
// down-the-line camera sits behind the hands at -X looking down the target line.
// ============================================================
import * as THREE from '/static/vendor/three.module.min.js';

const D2R = Math.PI / 180;
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const ease = t => t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
const lerp = (a, b, t) => a + (b - a) * t;

// ---------- poses ----------
// tilt: spine forward bend (deg) · side: spine side bend toward trail (deg)
// hip / sh: hip and shoulder turn (deg, + = away from target)
// pz / py: pelvis shift toward the ball / down (m) · knee: extra knee bend cue
// hand: hands in the CHEST frame [across → lead, along spine ↑, out of chest]
// club: shaft direction in the chest frame (normalised) · cl: club length factor
// head: head offset [x, y] in m · feet: stance half-width (m) · lead: extra lead-foot x
// lift: lead heel lift (m) · cross: arms crossed + club on chest · spine: club on back
const POSES = {
  stand:     { tilt: 4,  side: 0,  hip: 0,   sh: 0,   pz: .06, py: -.03, hand: [0, -.62, .06],  club: [0, -1, .25], arms: 'hang', noClub: 1 },
  address:   { tilt: 36, side: 8,  hip: 0,   sh: 0,   pz: 0,   py: 0,    hand: [.04, -.5, .3],  club: [.05, -.62, .78] },
  half_back: { tilt: 36, side: 6,  hip: 22,  sh: 50,  hand: [-.30, -.30, .38], club: [-.15, .95, .25], cl: 1 },
  top:       { tilt: 37, side: 4,  hip: 45,  sh: 92,  hand: [-.36, .12, .30],  club: [-.05, .12, -1] },
  pump:      { tilt: 36, side: 8,  hip: 35,  sh: 85,  hand: [-.34, -.18, .28], club: [-.2, .55, -.8] },
  delivery:  { tilt: 36, side: 12, hip: 15,  sh: 55,  hand: [-.24, -.36, .32], club: [-.62, .55, -.55] },
  impact:    { tilt: 34, side: 14, hip: -38, sh: -5,  hand: [.08, -.5, .3],   club: [.08, -.6, .79] },
  early_ext: { tilt: 26, side: 12, hip: -30, sh: -5,  pz: .07, py: .03, hand: [.1, -.5, .28], club: [.1, -.62, .78] },
  ott:       { tilt: 36, side: 6,  hip: 10,  sh: 75,  hand: [-.12, -.12, .45], club: [.1, .4, .9] },
  finish:    { tilt: 10, side: -8, hip: -88, sh: -110, pz: .02, py: -.02, hand: [.30, .18, .22], club: [-.55, .2, -.8], head: [.03, 0] },
  // crossed-arms turn
  x_addr:    { tilt: 36, side: 0,  hip: 0,   sh: 0,   cross: 1, noClub: 1 },
  x_back:    { tilt: 36, side: 0,  hip: 40,  sh: 90,  cross: 1, noClub: 1 },
  x_thru:    { tilt: 32, side: 0,  hip: -60, sh: -95, cross: 1, noClub: 1 },
  // putting: arms hang, shoulders rock
  p_addr:    { tilt: 42, side: 0, hip: 0, sh: 0, feet: .16, hand: [0, -.52, .26], club: [0, -.86, .5], cl: .86, putter: 1, rock: 0 },
  p_back:    { tilt: 42, side: 0, hip: 0, sh: 0, feet: .16, hand: [-.08, -.51, .26], club: [-.1, -.85, .5], cl: .86, putter: 1, rock: 7 },
  p_thru:    { tilt: 42, side: 0, hip: 0, sh: 0, feet: .16, hand: [.1, -.5, .26], club: [.13, -.84, .5], cl: .86, putter: 1, rock: -9 },
  p_peek:    { tilt: 42, side: 0, hip: 0, sh: -6, feet: .16, hand: [.1, -.5, .26], club: [.13, -.84, .5], cl: .86, putter: 1, rock: -9, head: [.03, .02], look: 1 },
};
const DEF = { tilt: 36, side: 0, hip: 0, sh: 0, pz: 0, py: 0, rock: 0, hand: [.04, -.5, .3], club: [.05, -.62, .78], cl: 1,
              head: [0, 0], feet: .2, lead: 0, lift: 0, cross: 0, spine: 0, noClub: 0, putter: 0, look: 0 };
// 2D drill files use a few extra keys; translate them
function fromSet(s) {
  const o = {};
  if (!s) return o;
  if (s.feet != null) o.feet = s.feet / 110;
  if (s.lead != null) o.lead = s.lead / 110;
  if (s.lift != null) o.lift = s.lift / 110;
  if (s.sh != null) o.sh = s.sh;
  if (s.hp != null) o.hip = s.hp;
  if (s.spineClub != null) o.spine = s.spineClub;
  if (s.noClub != null) o.noClub = s.noClub;
  if (s.hy != null) o.py = -s.hy / 110;
  if (s.phi != null) o.phiScale = s.phi;
  return o;
}

function poseAt(anim, time) {
  const keys = anim.keys, T = keys[keys.length - 1].t, t = time % T;
  let i = 0;
  while (i < keys.length - 2 && keys[i + 1].t <= t) i++;
  const a = keys[i], b = keys[i + 1];
  const u = b.t > a.t ? ease(Math.min(1, (t - a.t) / (b.t - a.t))) : 1;
  const full = k => {
    const p = Object.assign({}, DEF, fromSet(anim.base), POSES[k.pose] || {}, fromSet(k.set));
    // a 'phi' override scales the arm swing (e.g. a three-quarter backswing)
    if (p.phiScale != null) {
      const ref = p.putter ? (k.pose === 'p_back' ? 14 : -17) : 128;
      const f = p.phiScale / ref;
      const base = POSES.address;
      p.hand = p.hand.map((v, j) => lerp(base.hand[j], v, f));
    }
    return p;
  };
  const pa = full(a), pb = full(b), p = {};
  for (const k in pa) {
    if (Array.isArray(pa[k])) p[k] = pa[k].map((v, j) => lerp(v, pb[k][j], u));
    else if (typeof pa[k] === 'number') p[k] = lerp(pa[k], pb[k] ?? pa[k], u);
    else p[k] = pa[k];
  }
  ['cross', 'spine', 'noClub', 'putter'].forEach(f => { p[f] = (u < .5 ? pa[f] : pb[f]) || 0; });
  p.arms = (u < .5 ? pa.arms : pb.arms);
  const cap = (u < .5 ? a : b).say || a.say || '';
  let beat = '';
  (anim.beats || []).forEach(bt => { if (t >= bt.t && t < bt.t + (bt.d || .22)) beat = bt.say; });
  return { p, cap, beat };
}

// ---------- shared renderer + scene ----------
let R = null;
function setup() {
  if (R) return R;
  const canvas = document.createElement('canvas');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const css = getComputedStyle(document.documentElement);
  const col = (v, d) => new THREE.Color((css.getPropertyValue(v) || d).trim() || d);
  const PAPER = col('--paper-2', '#E6E0D2'), INK = col('--ink', '#121614'), TRACER = col('--tracer', '#FF5B1F'),
        TURF = col('--turf', '#1E6B43'), OCHRE = col('--ochre', '#C98A12'), MUTED = col('--ink-3', '#6B736E');
  const scene = new THREE.Scene();
  scene.background = PAPER;
  scene.fog = new THREE.Fog(PAPER, 6, 11);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8170, 1.25));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(-1.5, 4, 2.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -2, right: 2, top: 2, bottom: -2, near: .5, far: 10 });
  sun.shadow.radius = 4;
  scene.add(sun);

  // ground: a mat with a faint grid and the target line
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(14, 14), new THREE.ShadowMaterial({ opacity: .18 }));
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
  const grid = new THREE.GridHelper(8, 32, MUTED, MUTED);
  grid.material.transparent = true; grid.material.opacity = .16; grid.position.y = .001; scene.add(grid);
  const lineMat = new THREE.MeshBasicMaterial({ color: TURF, transparent: true, opacity: .55 });
  const tline = new THREE.Mesh(new THREE.BoxGeometry(5, .004, .012), lineMat);
  tline.position.set(1.2, .002, .62); scene.add(tline);

  const clay = new THREE.MeshStandardMaterial({ color: INK.clone().lerp(new THREE.Color('#2a302d'), .5), roughness: .62, metalness: .05 });
  const clayLight = new THREE.MeshStandardMaterial({ color: new THREE.Color('#E9E3D5'), roughness: .7 });
  const clubMat = new THREE.MeshStandardMaterial({ color: TRACER, roughness: .4, metalness: .2 });
  const propMat = new THREE.MeshStandardMaterial({ color: MUTED, roughness: .8 });
  const stickMat = new THREE.MeshStandardMaterial({ color: OCHRE, roughness: .6 });
  const teeMat = new THREE.MeshStandardMaterial({ color: TURF, roughness: .6 });
  const markMat = new THREE.MeshBasicMaterial({ color: TURF });

  const body = new THREE.Group(); scene.add(body);
  const cast = m => { m.castShadow = true; return m; };
  // a limb is a unit capsule we stretch between two joints
  function limb(r, mat = clay) {
    const m = cast(new THREE.Mesh(new THREE.CapsuleGeometry(r, 1, 6, 12), mat));
    m.userData.r = r; body.add(m); return m;
  }
  const UP = V(0, 1, 0);
  function place(m, a, b, r) {
    const d = b.clone().sub(a), len = d.length();
    m.position.copy(a).addScaledVector(d, .5);
    m.quaternion.setFromUnitVectors(UP, d.normalize());
    m.scale.set(1, Math.max(.001, len) / 1, 1);   // capsule core length 1, caps add 2r
  }
  const parts = {
    thighL: limb(.062), thighR: limb(.062), shinL: limb(.05), shinR: limb(.05),
    footL: cast(new THREE.Mesh(new THREE.BoxGeometry(.1, .07, .27), clay)), footR: cast(new THREE.Mesh(new THREE.BoxGeometry(.1, .07, .27), clay)),
    pelvis: limb(.12), torso: limb(.135), chest: limb(.11), neck: limb(.045),
    head: cast(new THREE.Mesh(new THREE.SphereGeometry(.105, 24, 16), clayLight)),
    uarmL: limb(.045), uarmR: limb(.045), farmL: limb(.04), farmR: limb(.04),
    hands: cast(new THREE.Mesh(new THREE.SphereGeometry(.052, 16, 12), clayLight)),
    shaft: cast(new THREE.Mesh(new THREE.CylinderGeometry(.009, .009, 1, 8), clubMat)),
    clubHead: cast(new THREE.Mesh(new THREE.BoxGeometry(.1, .045, .06), clubMat)),
    hipMark: new THREE.Mesh(new THREE.SphereGeometry(.035, 12, 8), markMat),
  };
  body.add(parts.footL, parts.footR, parts.head, parts.hands, parts.shaft, parts.clubHead, parts.hipMark);
  // nose: so you can see which way the head faces
  const nose = new THREE.Mesh(new THREE.ConeGeometry(.025, .06, 10), clayLight);
  nose.rotation.x = Math.PI / 2; nose.position.set(0, -.01, .11); parts.head.add(nose);

  const ball = cast(new THREE.Mesh(new THREE.SphereGeometry(.028, 16, 12), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: .3 })));
  scene.add(ball);
  // props
  const props = new THREE.Group(); scene.add(props);
  const chair = new THREE.Group();
  [[-.2, .23, -.2], [.2, .23, -.2], [-.2, .23, -.58], [.2, .23, -.58]].forEach(([x, y, z]) => {
    const leg = cast(new THREE.Mesh(new THREE.BoxGeometry(.035, .46, .035), propMat)); leg.position.set(x, y, z); chair.add(leg);
  });
  const seat = cast(new THREE.Mesh(new THREE.BoxGeometry(.46, .04, .42), propMat)); seat.position.set(0, .47, -.39); chair.add(seat);
  const back = cast(new THREE.Mesh(new THREE.BoxGeometry(.46, .5, .035), propMat)); back.position.set(0, .73, -.2); chair.add(back);
  props.add(chair);
  const stick = cast(new THREE.Mesh(new THREE.CylinderGeometry(.008, .008, 1.9, 8), stickMat));
  props.add(stick);
  const teeGeo = new THREE.CylinderGeometry(.006, .003, .05, 8);
  const tees = [0, 1].map(() => { const t = cast(new THREE.Mesh(teeGeo, teeMat)); props.add(t); return t; });
  const coin = new THREE.Mesh(new THREE.CylinderGeometry(.013, .013, .003, 20), stickMat); props.add(coin);
  const chestClub = cast(new THREE.Mesh(new THREE.CylinderGeometry(.01, .01, .95, 8), clubMat)); body.add(chestClub);

  const camera = new THREE.PerspectiveCamera(30, 1, .1, 30);
  R = { renderer, scene, camera, parts, ball, chair, stick, tees, coin, chestClub, body, size: 0 };
  return R;
}

// ---------- joints from a pose ----------
const tmp = new THREE.Vector3();
function ik(a, b, l1, l2, hint) {
  // knee/elbow position bending toward `hint`
  const d = b.clone().sub(a); let len = d.length();
  len = Math.min(len, l1 + l2 - 1e-3);
  const dir = d.normalize();
  const x = (l1 * l1 - l2 * l2 + len * len) / (2 * len);
  const h = Math.sqrt(Math.max(0, l1 * l1 - x * x));
  const side = hint.clone().sub(dir.clone().multiplyScalar(hint.dot(dir))).normalize();
  return a.clone().addScaledVector(dir, x).addScaledVector(side, h);
}
function joints(p) {
  const feet = p.feet;
  const ankL = V(feet + p.lead, .08 + p.lift, 0), ankR = V(-feet, .08, 0);     // L = lead (target side, +X)
  // pelvis: hips sit back (−Z) and drop as the golfer hinges
  const pel = V(0, .95 - .03 * Math.sin(p.tilt * D2R) + p.py, -.11 * Math.sin(p.tilt * D2R) / Math.sin(36 * D2R) + p.pz);
  const qHip = new THREE.Quaternion().setFromAxisAngle(V(0, 1, 0), -p.hip * D2R);
  const hipL = pel.clone().add(V(.1, 0, 0).applyQuaternion(qHip)), hipR = pel.clone().add(V(-.1, 0, 0).applyQuaternion(qHip));
  const kneeL = ik(ankL, hipL, .44, .46, V(0, 0, 1)), kneeR = ik(ankR, hipR, .44, .46, V(0, 0, 1));
  // spine: tilt toward the ball, side-bend away from the target, then the shoulders turn about it
  const qTilt = new THREE.Quaternion().setFromAxisAngle(V(1, 0, 0), p.tilt * D2R);
  const qSide = new THREE.Quaternion().setFromAxisAngle(V(0, 0, 1), p.side * D2R);
  const spineUp = V(0, 1, 0).applyQuaternion(qSide).applyQuaternion(qTilt);
  const qTurn = new THREE.Quaternion().setFromAxisAngle(spineUp, -p.sh * D2R);
  const qRock = new THREE.Quaternion().setFromAxisAngle(V(0, 0, 1).applyQuaternion(qTilt), -p.rock * D2R);
  const chestQ = qRock.clone().multiply(qTurn).multiply(qTilt).multiply(qSide);   // chest frame
  const waist = pel.clone().addScaledVector(spineUp, .22);
  const chest = pel.clone().addScaledVector(spineUp, .5);
  const shL = chest.clone().add(V(.19, .02, 0).applyQuaternion(chestQ)), shR = chest.clone().add(V(-.19, .02, 0).applyQuaternion(chestQ));
  // head: stays roughly level, looks down at the ball (or toward the target on a peek)
  const neckTop = chest.clone().addScaledVector(spineUp, .16);
  const headC = neckTop.clone().add(V(p.head[0], .1 + p.head[1], .06));
  // hands / club in the chest frame
  const hands = chest.clone().add(V(...p.hand).applyQuaternion(chestQ));
  const clubDir = V(...p.club).normalize().applyQuaternion(chestQ);
  const elbowHint = V(0, -1, 0).add(V(0, 0, -.4));
  return { ankL, ankR, kneeL, kneeR, hipL, hipR, pel, waist, chest, shL, shR, neckTop, headC, hands, clubDir, chestQ, spineUp, qHip, elbowHint };
}

function poseScene(p, anim) {
  const r = R, P = r.parts, j = joints(p);
  const place = (m, a, b) => {
    const d = b.clone().sub(a), len = d.length();
    m.position.copy(a).addScaledVector(d, .5);
    m.quaternion.setFromUnitVectors(V(0, 1, 0), d.clone().normalize());
    m.scale.set(1, Math.max(.001, len) / (1 + 2 * (m.userData.r || 0)), 1);
  };
  place(P.thighL, j.hipL, j.kneeL); place(P.thighR, j.hipR, j.kneeR);
  place(P.shinL, j.kneeL, j.ankL); place(P.shinR, j.kneeR, j.ankR);
  P.footL.position.copy(j.ankL).add(V(.02, -.045, .07)); P.footL.rotation.set(0, -.25, 0);
  P.footR.position.copy(j.ankR).add(V(-.02, -.045, .07)); P.footR.rotation.set(0, .1, 0);
  if (p.lift > .01) P.footL.rotation.x = -.35;
  place(P.pelvis, j.hipL, j.hipR); P.pelvis.scale.y *= .55;
  place(P.torso, j.pel, j.waist); place(P.chest, j.waist, j.chest.clone().addScaledVector(j.spineUp, .04));
  place(P.neck, j.chest, j.neckTop);
  P.head.position.copy(j.headC);
  P.head.rotation.set(.5, (p.look ? .9 : 0) - p.sh * D2R * .12, 0);
  P.hipMark.visible = !!anim.hipMark;
  P.hipMark.position.copy(j.pel).add(V(0, 0, -.13));

  let hands = j.hands;
  if (p.cross) {
    // forearms folded across the chest, club resting on the shoulders' line
    const mid = j.chest.clone().add(V(0, -.12, .16).applyQuaternion(j.chestQ));
    const eL = j.shL.clone().add(V(-.02, -.22, .1).applyQuaternion(j.chestQ)), eR = j.shR.clone().add(V(.02, -.22, .1).applyQuaternion(j.chestQ));
    place(P.uarmL, j.shL, eL); place(P.uarmR, j.shR, eR);
    place(P.farmL, eL, mid.clone().add(V(-.12, .04, 0).applyQuaternion(j.chestQ)));
    place(P.farmR, eR, mid.clone().add(V(.12, .04, 0).applyQuaternion(j.chestQ)));
    hands = mid;
    r.chestClub.visible = true;
    r.chestClub.position.copy(j.chest.clone().add(V(0, -.04, .15).applyQuaternion(j.chestQ)));
    r.chestClub.quaternion.copy(j.chestQ).multiply(new THREE.Quaternion().setFromAxisAngle(V(0, 0, 1), Math.PI / 2));
  } else if (p.spine > .5) {
    // club held down the back: touching head, upper back and tailbone
    r.chestClub.visible = true;
    const back = V(0, 0, -.16).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), j.spineUp));
    const mid = j.pel.clone().addScaledVector(j.spineUp, .42).add(back);
    r.chestClub.position.copy(mid);
    r.chestClub.quaternion.setFromUnitVectors(V(0, 1, 0), j.spineUp);
    const top = j.pel.clone().addScaledVector(j.spineUp, .82).add(back), low = j.pel.clone().addScaledVector(j.spineUp, .02).add(back);
    const eR = ik(j.shR, top, .3, .28, V(-1, 1, -1)), eL = ik(j.shL, low, .3, .28, V(1, -.5, -1));
    place(P.uarmR, j.shR, eR); place(P.farmR, eR, top); place(P.uarmL, j.shL, eL); place(P.farmL, eL, low);
    hands = top;
  } else {
    r.chestClub.visible = false;
    const out = j.shL.clone().sub(j.shR).normalize();
    const eL = ik(j.shL, hands, .3, .28, j.elbowHint.clone().addScaledVector(out, .5));
    const eR = ik(j.shR, hands, .3, .28, j.elbowHint.clone().addScaledVector(out, -.5));
    place(P.uarmL, j.shL, eL); place(P.uarmR, j.shR, eR);
    place(P.farmL, eL, hands); place(P.farmR, eR, hands);
  }
  P.hands.position.copy(hands);

  const showClub = !p.noClub && !p.cross && !(p.spine > .5);
  P.shaft.visible = P.clubHead.visible = showClub;
  if (showClub) {
    const len = (p.putter ? .86 : 1.0) * p.cl;
    const end = hands.clone().addScaledVector(j.clubDir, len);
    place(P.shaft, hands, end); P.shaft.scale.y = len;
    P.clubHead.position.copy(end);
    P.clubHead.quaternion.setFromUnitVectors(V(1, 0, 0), V(j.clubDir.x, 0, j.clubDir.z).lengthSq() > 1e-4 ? V(1, 0, 0) : V(1, 0, 0));
    P.clubHead.position.y = Math.max(P.clubHead.position.y, .02);
  }
  return j;
}

// ---------- cameras ----------
const VIEWS = {
  fo:  { az: 0,   el: 6,  dist: 3.9, look: [0, .74, .2] },
  dtl: { az: -90, el: 7,  dist: 3.9, look: [0, .76, .3] },
};
function aim(cam, az, el, dist, look) {
  const a = az * D2R, e = el * D2R;
  cam.position.set(look[0] + dist * Math.sin(a) * Math.cos(e), look[1] + dist * Math.sin(e), look[2] + dist * Math.cos(a) * Math.cos(e));
  cam.lookAt(...look);
}

// ---------- per-drill viewer ----------
const live = new Set();
let rafId = 0;
function loop(now) {
  rafId = 0;
  if (!live.size) return;
  for (const v of live) v.draw(now);
  rafId = requestAnimationFrame(loop);
}

function mount(container, anim, title) {
  const r = setup();
  const out = document.createElement('canvas');
  out.className = 'fig3d'; out.setAttribute('role', 'img'); out.setAttribute('aria-label', title || 'Drill demonstration');
  container.appendChild(out);
  const ui = document.createElement('div'); ui.className = 'fig3d-ui';
  ui.innerHTML = `<span class="cap"></span><span class="beat"></span>
    <div class="views"><button type="button" data-v="fo">Face-on</button><button type="button" data-v="dtl">Down-the-line</button></div>`;
  container.appendChild(ui);
  const capEl = ui.querySelector('.cap'), beatEl = ui.querySelector('.beat');
  const home = Object.assign({}, VIEWS[anim.view], anim.cam || {});
  const view = { az: home.az, el: home.el, target: null, ball: null };
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const st = { t0: performance.now(), paused: false, pausedAt: 0 };
  const markView = () => ui.querySelectorAll('[data-v]').forEach(b => b.classList.toggle('on', Math.abs(((view.az - VIEWS[b.dataset.v].az) % 360 + 540) % 360 - 180) < 8));

  function draw(now) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.round(container.clientWidth * dpr) || 400;
    if (out.width !== w || out.height !== w) { out.width = w; out.height = w; }
    if (r.size !== w) { r.renderer.setSize(w, w, false); r.size = w; }
    // ease toward a chosen camera
    if (view.target) {
      const d = ((view.target.az - view.az) % 360 + 540) % 360 - 180;
      view.az += d * .12; view.el += (view.target.el - view.el) * .12;
      if (Math.abs(d) < .3) { view.az = view.target.az; view.target = null; }
    }
    const t = reduce ? (anim.keys.find(k => k.key) || anim.keys[1]).t : ((st.paused ? st.pausedAt : now - st.t0) / 1000);
    const f = poseAt(anim, t);
    const j = poseScene(f.p, anim);
    // props for this drill
    const props = anim.props || [];
    r.chair.visible = props.includes('chair'); r.stick.visible = props.includes('stick_head');
    r.tees.forEach(x => x.visible = props.includes('tees_gate') || props.includes('tees_ladder'));
    r.coin.visible = props.includes('coin');
    const first = poseAt(anim, 0).p;
    if (!view.ball) {        // ball sits where the club rests at the first key
      poseScene(first, anim);
      view.ball = [r.parts.clubHead.position.x, r.parts.clubHead.position.z + .02];
      poseScene(f.p, anim);
    }
    const [ballX, ballZ] = view.ball;
    r.ball.visible = anim.ball !== false && !first.cross && !(first.spine > .5) && !first.noClub;
    r.ball.position.set(ballX, .021, ballZ);
    r.coin.position.set(ballX, .0015, ballZ);
    if (props.includes('coin')) r.ball.position.y = .024;
    if (props.includes('tees_gate')) { r.tees[0].position.set(ballX, .025, ballZ - .07); r.tees[1].position.set(ballX, .025, ballZ + .07); }
    if (props.includes('tees_ladder')) { r.tees[0].position.set(ballX - .28, .025, ballZ); r.tees[1].position.set(ballX + .36, .025, ballZ); }
    r.stick.position.set(.23, .95, .12);
    r.chair.position.set(0, 0, joints(first).pel.z + .03);   // chair back just behind the hips at address
    aim(r.camera, view.az, view.el, home.dist, home.look);
    r.renderer.render(r.scene, r.camera);
    const ctx = out.getContext('2d');
    ctx.drawImage(r.renderer.domElement, 0, 0);
    capEl.textContent = f.cap; beatEl.textContent = f.beat;
  }

  // drag to orbit
  let drag = null;
  out.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, az: view.az, el: view.el, moved: false }; out.setPointerCapture(e.pointerId); });
  out.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
    view.target = null;
    view.az = drag.az - dx * .45; view.el = Math.max(-2, Math.min(60, drag.el + dy * .25));
    markView();
    if (!live.has(api) || st.paused) draw(performance.now());
  });
  out.addEventListener('pointerup', e => {
    if (drag && !drag.moved) api.toggle();
    drag = null;
  });
  ui.querySelector('.views').addEventListener('click', e => {
    const b = e.target.closest('[data-v]'); if (!b) return;
    view.target = { az: VIEWS[b.dataset.v].az, el: VIEWS[b.dataset.v].el };
    ui.querySelectorAll('[data-v]').forEach(x => x.classList.toggle('on', x === b));
    if (st.paused || !live.has(api)) { const tick = () => { draw(performance.now()); if (view.target) requestAnimationFrame(tick); }; tick(); }
  });

  const api = {
    draw,
    get paused() { return st.paused; },
    start() { live.add(api); if (!rafId) rafId = requestAnimationFrame(loop); },
    stop() { live.delete(api); },
    toggle() {
      st.paused = !st.paused;
      if (st.paused) st.pausedAt = performance.now() - st.t0; else st.t0 = performance.now() - st.pausedAt;
      container.dispatchEvent(new CustomEvent('figpause', { detail: st.paused }));
      return st.paused;
    },
    renderAt(sec) { st.paused = true; st.pausedAt = sec * 1000; draw(performance.now()); },
  };
  markView();
  draw(performance.now());
  if (!reduce) api.start();
  return api;
}

function supported() {
  try { const c = document.createElement('canvas'); return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl'))); }
  catch (e) { return false; }
}
window.FIG3D = { mount, supported, POSES, poseAt };
