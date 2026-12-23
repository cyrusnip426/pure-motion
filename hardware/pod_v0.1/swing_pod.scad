// =====================================================================
// Swing sensor pod — modular mounts for golf club and baseball/softball bat
// Sport Analyser validation rig, v0.1 (first draft, parametric)
//
// One sealed pod holds the electronics. It twist-locks (bayonet, 35° turn)
// into a sport-specific adapter. Lugs are spaced unevenly (0/115/235°) so the
// pod only fits ONE way: the sensor axes always line up with the shaft.
//
// ALL dimensions in mm. Values marked MEASURE or VERIFY must be checked with
// calipers / datasheets before printing — they are placeholders.
//
// Export one part at a time:   openscad -D 'part="pod_body"' -o pod_body.stl swing_pod.scad
// parts: pod_body, pod_lid, golf_adapter, bat_half, assembly
// =====================================================================
part = "assembly";
$fn = 96;

// ---------- Electronics (VERIFY against the parts you receive) ----------
xiao_l = 21.0;  xiao_w = 17.8;     // Seeed XIAO ESP32-S3 board outline   VERIFY
imu_l  = 25.4;  imu_w  = 17.8;     // Adafruit 1.0" x 0.7" sensor breakout VERIFY
imu_hole_spacing = 20.32;          // breakout mounting-hole spacing      VERIFY
bat_l = 25; bat_w = 20; bat_t = 4; // LiPo ~150 mAh ("402025" size)       VERIFY
usb_w = 12.5; usb_h = 7.0;         // USB-C opening: big enough for a cable plug's overmold, since the port sits ~2 mm inside the round wall
usb_z = 9.0;                       // USB-C centre height above pod floor VERIFY in fit test
led_d = 5.2;                       // 5 mm LED
btn_d = 4.2;                       // 6x6 tact switch stem
sw_w = 8.6;  sw_h = 4.0;           // mini slide switch slot

// ---------- Pod ----------
pod_od    = 38;     // outside diameter
pod_wall  = 2.0;
pod_floor = 2.4;
pod_cav_h = 18;     // inside height: sensor + board + battery stack
lid_t     = 2.0;

// ---------- Bayonet (shared by pod and adapters) ----------
boss_r  = 11.0;     // pod boss radius
boss_h  = 6.0;      // boss height below pod floor
lug_r   = 13.0;     // lug outer radius
lug_w   = 5.0;      // lug width
lug_h   = 2.5;      // lug height
lug_angles = [0, 115, 235];   // uneven = keyed, fits one way only
twist   = 35;       // degrees to lock
clr     = 0.2;      // print clearance per side
sock_r  = boss_r + clr;
sock_d  = boss_h + 0.5;
chan_r  = lug_r + 0.4;
chan_w  = lug_w + 0.6;
chan_h  = lug_h + 0.75;   // 0.5 below the lug, 0.25 above it when seated
sock_od = 2 * (chan_r + 2.4);  // outside of the socket block (~31 mm)

// ---------- Golf adapter (MEASURE your grip) ----------
grip_d     = 24.0;  // grip diameter at the butt end            MEASURE
grip_depth = 26;    // how far the sleeve slides over the grip
golf_wall  = 2.4;
slit_w     = 2.5;   // lets the hose clamp squeeze the sleeve
clamp_w    = 9;     // hose-clamp band width (groove)

// ---------- Bat adapter (MEASURE your bat) ----------
knob_d   = 45.0;    // knob diameter                             MEASURE
knob_t   = 10.0;    // knob thickness                             MEASURE
handle_d = 25.0;    // handle diameter just above the knob       MEASURE
bat_wall = 3.0;
m3_clear = 3.4;  m3_nut_af = 5.7;

// =====================================================================
module lugs() {
  for (a = lug_angles) rotate([0, 0, a])
    translate([boss_r - 0.5, -lug_w / 2, -boss_h]) cube([lug_r - boss_r + 0.5, lug_w, lug_h]);
}

module pod_body() {
  difference() {
    union() {
      cylinder(d = pod_od, h = pod_floor + pod_cav_h);
      translate([0, 0, -boss_h]) cylinder(r = boss_r, h = boss_h);   // bayonet boss
      lugs();
    }
    translate([0, 0, pod_floor]) cylinder(d = pod_od - 2 * pod_wall, h = pod_cav_h + 1);
    translate([0, 0, -boss_h - 0.1]) cylinder(d = 12, h = boss_h - 0.8);   // lighten the boss
    // USB-C port (side, at 90°)
    rotate([0, 0, 90]) translate([pod_od / 2 - pod_wall - 0.5, -usb_w / 2, pod_floor + usb_z - usb_h / 2])
      cube([pod_wall + 1, usb_w, usb_h]);
    // power switch slot (side, at 270°)
    rotate([0, 0, 270]) translate([pod_od / 2 - pod_wall - 0.5, -sw_w / 2, pod_floor + pod_cav_h - sw_h - 2])
      cube([pod_wall + 1, sw_w, sw_h]);
  }
  // standoffs for the sensor breakout: screwed to the floor so it can't rattle
  for (s = [-1, 1]) translate([s * imu_hole_spacing / 2, 0, pod_floor])
    difference() { cylinder(d = 4.6, h = 2.5); cylinder(d = 1.9, h = 3); }   // M2 self-tapping
}

module pod_lid() {
  inner = pod_od - 2 * pod_wall - 2 * clr;
  difference() {
    union() {
      cylinder(d = pod_od, h = lid_t);
      translate([0, 0, -3]) cylinder(d = inner, h = 3);      // press-fit lip
    }
    translate([0, 0, -3.1]) cylinder(d = inner - 2.4, h = 3.1);
    translate([0, 8, -1]) cylinder(d = led_d, h = lid_t + 2);    // sync LED, faces the camera
    translate([0, -8, -1]) cylinder(d = btn_d, h = lid_t + 2);   // record button
  }
}

// Female bayonet socket, cut downward from z = 0
module socket_cut() {
  lw_deg = 2 * atan((chan_w / 2) / (sock_r - 0.5));   // angular width at the inner edge, so the square lug clears everywhere
  translate([0, 0, -sock_d]) cylinder(r = sock_r, h = sock_d + 0.1);
  for (a = lug_angles) {
    rotate([0, 0, a]) translate([sock_r - 0.5, -chan_w / 2, -sock_d]) cube([chan_r - sock_r + 0.5, chan_w, sock_d + 0.1]);
    rotate([0, 0, a - lw_deg / 2]) translate([0, 0, -sock_d])
      rotate_extrude(angle = twist + lw_deg) translate([sock_r - 0.5, 0]) square([chan_r - sock_r + 0.5, chan_h]);
  }
  // M3 set screw, radial, between two lugs — backs up the twist-lock
  rotate([0, 0, 60]) translate([0, 0, -1.8]) rotate([0, 90, 0]) cylinder(d = 2.5, h = sock_od);
}

module golf_adapter() {
  sl_od = grip_d + 2 * clr + 2 * golf_wall;
  top_z = grip_depth;
  difference() {
    union() {
      cylinder(d = sl_od, h = top_z);                               // sleeve over the grip
      translate([0, 0, top_z]) cylinder(d1 = sl_od, d2 = sock_od, h = 2);
      translate([0, 0, top_z + 2]) cylinder(d = sock_od, h = sock_d + 1);  // socket block
    }
    translate([0, 0, -0.1]) cylinder(d = grip_d + 2 * clr, h = top_z + 0.1);
    translate([0, 0, top_z + 2 + sock_d + 1]) socket_cut();
    translate([-slit_w / 2, 0, -0.1]) cube([slit_w, sl_od, top_z - 4]);     // clamp slit
    translate([0, 0, 6]) difference() {                                       // hose-clamp groove
      cylinder(d = sl_od + 1, h = clamp_w); cylinder(d = sl_od - 1.2, h = clamp_w); }
  }
}

// Two identical halves clamp around the knob; print each flat on its split face.
module bat_cup_full() {
  cup_od = knob_d + 2 * clr + 2 * bat_wall;
  cav_h = knob_t + 0.6;
  h = bat_wall + cav_h + bat_wall;
  difference() {
    union() {
      cylinder(d = cup_od, h = h);
      translate([0, 0, -(sock_d + 1)]) cylinder(d = sock_od, h = sock_d + 1);   // socket block on the knob face
      for (s = [-1, 1]) translate([-8, s * (cup_od / 2 + 1) - 5, 0]) cube([16, 10, h]);   // screw ears
    }
    translate([0, 0, bat_wall]) cylinder(d = knob_d + 2 * clr, h = cav_h);     // knob
    translate([0, 0, bat_wall + cav_h - 0.1]) cylinder(d = handle_d + 0.8, h = bat_wall + 0.2);  // handle neck
    // socket opens away from the bat; mirrored in y too because the pod sits flipped, so lugs and slots still match
    translate([0, 0, -(sock_d + 1)]) mirror([0, 0, 1]) mirror([0, 1, 0]) socket_cut();
    for (s = [-1, 1]) translate([-9, s * (cup_od / 2 + 1), h / 2]) rotate([0, 90, 0]) {
      cylinder(d = m3_clear, h = 18);
      cylinder(d = m3_nut_af / cos(30), h = 3, $fn = 6);                        // nut trap
    }
  }
}
module bat_half() { intersection() { bat_cup_full(); translate([0, -100, -50]) cube([100, 200, 150]); } }

// ---------- output ----------
if (part == "pod_body") pod_body();
if (part == "pod_lid") pod_lid();
if (part == "golf_adapter") golf_adapter();
if (part == "bat_half") rotate([0, -90, 0]) bat_half();   // flat on the split face for printing
if (part == "assembly") {
  // golf: adapter on the left, pod seated on it
  color("#3E8F84") golf_adapter();
  color("#E07A3F") translate([0, 0, grip_depth + 2 + sock_d + 1]) { pod_body(); translate([0, 0, pod_floor + pod_cav_h]) pod_lid(); }
  color("#2B2B2B", 0.5) translate([0, 0, -60]) cylinder(d = grip_d, h = 60 + grip_depth - 1);  // grip (reference)
  // bat: cup on the right, shown upside down (knob end up), pod seated
  translate([75, 0, 40]) rotate([180, 0, 0]) {
    color("#3E8F84") bat_cup_full();
    color("#E07A3F") translate([0, 0, -(sock_d + 1)]) rotate([180, 0, 0]) { pod_body(); translate([0, 0, pod_floor + pod_cav_h]) pod_lid(); }
    color("#2B2B2B", 0.5) union() { translate([0, 0, bat_wall]) cylinder(d = knob_d, h = knob_t);
      translate([0, 0, bat_wall + knob_t]) cylinder(d = handle_d, h = 50); }
  }
}

// ---------- exploded views, for the drawings only ----------
module electronics() {   // placeholder blocks to check the stack fits (VERIFY heights with real parts)
  color("#7B5EA7") translate([-imu_l / 2, -imu_w / 2, pod_floor + 2.5]) cube([imu_l, imu_w, 2.6]);      // sensor breakout on standoffs
  color("#2F6DB5") translate([14.3 - xiao_l, -xiao_w / 2, pod_floor + 7.5]) cube([xiao_l, xiao_w, 3.5]);   // XIAO, USB end toward the port
  color("#B8BEC6") translate([-bat_l / 2, -bat_w / 2, pod_floor + 12.5]) cube([bat_l, bat_w, bat_t]);   // LiPo
}
if (part == "exploded_golf") {
  color("#9AA3A8", 0.6) translate([0, 0, -45]) cylinder(d = grip_d, h = 45 + grip_depth - 1);
  color("#3E8F84") golf_adapter();
  color("#C9CDD1") translate([0, 0, 12]) difference() { cylinder(d = grip_d + 2 * golf_wall + 3, h = clamp_w - 1); cylinder(d = grip_d + 2 * golf_wall + 0.6, h = clamp_w); }  // hose clamp
  translate([0, 0, grip_depth + 2 + sock_d + 1 + 26]) rotate([0, 0, -twist]) {
    color("#E07A3F", 0.55) pod_body();
    rotate([0, 0, 90]) electronics();
    color("#E07A3F") translate([0, 0, pod_floor + pod_cav_h + 22]) pod_lid();
    color("#F2C94C") translate([0, 8, pod_floor + pod_cav_h + 26]) sphere(d = 5);    // LED
  }
}
if (part == "exploded_bat") {
  rotate([180, 0, 0]) {
    color("#9AA3A8", 0.6) union() { translate([0, 0, bat_wall]) cylinder(d = knob_d, h = knob_t); translate([0, 0, bat_wall + knob_t]) cylinder(d1 = handle_d, d2 = handle_d - 2, h = 60); }
    color("#3E8F84") intersection() { bat_cup_full(); translate([0, -100, -50]) cube([100, 200, 150]); }
    color("#5BB3A6") translate([-14, 0, 0]) intersection() { bat_cup_full(); translate([-100, -100, -50]) cube([100, 200, 150]); }
    translate([0, 0, -(sock_d + 1) - 26]) rotate([180, 0, 0]) rotate([0, 0, -twist]) color("#E07A3F") { pod_body(); translate([0, 0, pod_floor + pod_cav_h]) pod_lid(); }
  }
}
