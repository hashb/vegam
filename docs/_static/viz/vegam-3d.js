/* Interactive Three.js 3D viewer for the vegam documentation.
 *
 * Uses a single shared offscreen WebGLRenderer across all diagrams on a page
 * (copying each rendered frame onto the diagram's 2D canvas) so pages with
 * many animations never exhaust browser WebGL contexts.
 */
(function () {
  "use strict";

  const THREE = window.VEGAM_THREE;
  const REDUCED = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const BASE_COLOR = "#c4401c";
  const LIMITED_COLOR = "#0f7d8a";
  const DARK_SLATE = "#1f2e3b";
  const S2 = Math.SQRT1_2;

  // Shared state
  let sharedRenderer = null;
  let sharedCamera = null;
  let meshGeomsPromise = null;
  const particlePromises = {};

  function getRenderer() {
    if (!sharedRenderer) {
      sharedRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
      sharedRenderer.outputColorSpace = THREE.SRGBColorSpace;
      sharedRenderer.toneMapping = THREE.ACESFilmicToneMapping;
      sharedRenderer.toneMappingExposure = 1.0;
      sharedRenderer.setScissorTest(true);
      sharedCamera = new THREE.PerspectiveCamera(45, 16 / 9, 0.01, 40);
      sharedCamera.up.set(0, 0, 1);
    }
    return sharedRenderer;
  }

  function colorFromRGBA(rgba) {
    return new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
  }

  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function lerp(a, b, f) { return a + (b - a) * f; }

  // --------------------------------------------------- decompression helpers

  async function inflateBase64(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    if (typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("deflate");
      const writer = ds.writable.getWriter();
      writer.write(bytes);
      writer.close();
      const buf = await new Response(ds.readable).arrayBuffer();
      return new Uint8Array(buf);
    }
    throw new Error("This browser does not support DecompressionStream");
  }

  function loadMeshGeoms() {
    if (meshGeomsPromise) return meshGeomsPromise;
    meshGeomsPromise = (async function () {
      const pack = window.VEGAM_UR5E_MESHES;
      if (!pack) throw new Error("UR5e mesh bundle not loaded");
      const raw = await inflateBase64(pack.compressed);
      const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
      const out = {};
      for (const name of Object.keys(pack.meshes)) {
        const m = pack.meshes[name];
        const vCount = m.vCount;
        const pq = new Uint16Array(ab, m.pOff, vCount * 3);
        const nq = new Int8Array(ab, m.nOff, vCount * 3);
        const idx = new Uint16Array(ab, m.iOff, m.iCount);
        const [bx0, by0, bz0, bx1, by1, bz1] = m.bbox;
        const sx = (bx1 - bx0) / 65535;
        const sy = (by1 - by0) / 65535;
        const sz = (bz1 - bz0) / 65535;
        const pos = new Float32Array(vCount * 3);
        const nrm = new Float32Array(vCount * 3);
        for (let i = 0; i < vCount; i++) {
          const j = i * 3;
          pos[j] = bx0 + pq[j] * sx;
          pos[j + 1] = by0 + pq[j + 1] * sy;
          pos[j + 2] = bz0 + pq[j + 2] * sz;
          nrm[j] = nq[j] / 127;
          nrm[j + 1] = nq[j + 1] / 127;
          nrm[j + 2] = nq[j + 2] / 127;
        }
        const geom = new THREE.BufferGeometry();
        geom.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
        geom.setAttribute("normal", new THREE.Float32BufferAttribute(nrm, 3));
        geom.setIndex(new THREE.Uint16BufferAttribute(new Uint16Array(idx), 1));
        out[name] = geom;
      }
      return out;
    })();
    return meshGeomsPromise;
  }

  function decodeParticles(data, key) {
    const blob = data.particles.blobs[key];
    if (particlePromises[blob]) return particlePromises[blob];
    const count = data.particles.count;
    const scale = data.particles.scale;
    particlePromises[blob] = inflateBase64(blob).then(function (raw) {
      const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
      const deltas = new Int16Array(ab);
      const stride = count * 3;
      const nFrames = Math.floor(deltas.length / stride);
      const out = new Float32Array(nFrames * stride);
      const acc = new Int32Array(stride);
      for (let f = 0; f < nFrames; f++) {
        const off = f * stride;
        for (let i = 0; i < stride; i++) {
          acc[i] += deltas[off + i];
          out[off + i] = acc[i] * scale;
        }
      }
      return { frames: nFrames, count: count, xyz: out };
    });
    return particlePromises[blob];
  }

  // --------------------------------------------------- textures & geometry

  function makeCheckerTexture(c1, c2, repeat) {
    const c = document.createElement("canvas");
    c.width = 64;
    c.height = 64;
    const ctx = c.getContext("2d");
    const s1 = "#" + colorFromRGBA(c1).getHexString();
    const s2 = "#" + colorFromRGBA(c2).getHexString();
    ctx.fillStyle = s1;
    ctx.fillRect(0, 0, 64, 64);
    ctx.fillStyle = s2;
    ctx.fillRect(0, 0, 32, 32);
    ctx.fillRect(32, 32, 32, 32);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeat, repeat);
    tex.magFilter = THREE.LinearFilter;
    return tex;
  }

  function addBox(parent, size, pos, rgba, matOpts) {
    const geom = new THREE.BoxGeometry(size[0] * 2, size[1] * 2, size[2] * 2);
    const mat = new THREE.MeshStandardMaterial(Object.assign({
      color: colorFromRGBA(rgba),
      roughness: 0.6,
      metalness: 0.05,
    }, matOpts || {}));
    const mesh = new THREE.Mesh(geom, mat);
    if (pos) mesh.position.set(pos[0], pos[1], pos[2]);
    parent.add(mesh);
    return mesh;
  }

  function makeConnectorMesh(segments, radius, rgba) {
    const geom = new THREE.CylinderGeometry(radius, radius, 1, 6, 1, true);
    const mat = new THREE.MeshStandardMaterial({
      color: colorFromRGBA(rgba),
      roughness: 0.5,
      metalness: 0.0,
    });
    const inst = new THREE.InstancedMesh(geom, mat, Math.max(1, segments));
    inst.frustumCulled = false;
    inst.count = 0;
    return inst;
  }

  const _up = new THREE.Vector3(0, 1, 0);
  const _a = new THREE.Vector3();
  const _b = new THREE.Vector3();
  const _d = new THREE.Vector3();
  const _q = new THREE.Quaternion();
  const _m = new THREE.Matrix4();
  const _s = new THREE.Vector3();

  function setSegmentMatrix(inst, i, p0, p1) {
    _a.set(p0[0], p0[1], p0[2]);
    _b.set(p1[0], p1[1], p1[2]);
    _d.subVectors(_b, _a);
    const len = _d.length();
    if (len < 1e-6) {
      _s.set(0, 0, 0);
      _m.compose(_a, _q.identity(), _s);
      inst.setMatrixAt(i, _m);
      return;
    }
    _d.multiplyScalar(1 / len);
    _q.setFromUnitVectors(_up, _d);
    _a.add(_b).multiplyScalar(0.5);
    _s.set(1, len, 1);
    _m.compose(_a, _q, _s);
    inst.setMatrixAt(i, _m);
  }

  function setCameraFromView(camera, lookat, dist, azDeg, elDeg, aspect, fovy) {
    const az = (azDeg * Math.PI) / 180;
    const el = (elDeg * Math.PI) / 180;
    const ce = Math.cos(el);
    const fx = ce * Math.cos(az);
    const fy = ce * Math.sin(az);
    const fz = Math.sin(el);
    camera.fov = fovy || 45;
    camera.aspect = aspect;
    camera.up.set(0, 0, 1);
    camera.position.set(lookat[0] - dist * fx, lookat[1] - dist * fy, lookat[2] - dist * fz);
    camera.lookAt(lookat[0], lookat[1], lookat[2]);
    camera.updateProjectionMatrix();
  }

  // ----------------------------------------------------------- UR5e builder

  function buildSceneRig(geoms, sceneSpec, runData) {
    const type = sceneSpec.type || "default";
    const isDark = !!sceneSpec.dark;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(isDark ? 0x0b0d12 : 0xebeff3);

    // Lighting matching ur5e.py / light_painting.py
    const hemi = new THREE.HemisphereLight(
      isDark ? 0x454a58 : 0xf7f8fa,
      isDark ? 0x16181f : 0xcfd4d9,
      isDark ? 0.35 : 0.95
    );
    scene.add(hemi);
    const amb = new THREE.AmbientLight(0xffffff, isDark ? 0.25 : 0.45);
    scene.add(amb);
    const dir = new THREE.DirectionalLight(0xffffff, isDark ? 0.5 : 1.15);
    dir.position.set(-1.2, -1.8, 3.0);
    scene.add(dir);
    const fill = new THREE.DirectionalLight(0xffffff, isDark ? 0.15 : 0.4);
    fill.position.set(2.0, 1.5, 1.5);
    scene.add(fill);

    // Floor
    const floorTex = isDark
      ? makeCheckerTexture([0.16, 0.16, 0.18], [0.13, 0.13, 0.15], 16)
      : type === "default"
        ? makeCheckerTexture([0.93, 0.93, 0.93], [0.86, 0.86, 0.86], 16)
        : makeCheckerTexture([0.91, 0.92, 0.92], [0.88, 0.90, 0.90], 16);
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(8, 8),
      new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.92, metalness: 0.0 })
    );
    scene.add(floor);

    // UR5e materials
    const mats = {
      black: new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.04, 0.04, 0.045]), roughness: 0.55, metalness: 0.25, side: THREE.DoubleSide }),
      jointgray: new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.278, 0.278, 0.278]), roughness: 0.45, metalness: 0.4, side: THREE.DoubleSide }),
      linkgray: new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.82, 0.82, 0.82]), roughness: 0.4, metalness: 0.2, side: THREE.DoubleSide }),
      urblue: new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.49, 0.678, 0.80]), roughness: 0.42, metalness: 0.15, side: THREE.DoubleSide }),
    };

    function addPart(parent, name, matName) {
      const mesh = new THREE.Mesh(geoms[name], mats[matName]);
      parent.add(mesh);
      return mesh;
    }

    function addJointLink(parent, pos, quatWxyz, axisVec, parts) {
      const offset = new THREE.Group();
      offset.position.set(pos[0], pos[1], pos[2]);
      offset.quaternion.set(quatWxyz[1], quatWxyz[2], quatWxyz[3], quatWxyz[0]);
      parent.add(offset);
      const rot = new THREE.Group();
      offset.add(rot);
      for (const [mName, matName] of parts) addPart(rot, mName, matName);
      return { rot: rot, axis: new THREE.Vector3(axisVec[0], axisVec[1], axisVec[2]) };
    }

    // Exact MuJoCo ur5e.xml kinematic tree
    const base = new THREE.Group();
    base.quaternion.set(0, 0, -1, 0);
    scene.add(base);
    addPart(base, "base_0", "black");
    addPart(base, "base_1", "jointgray");

    const j0 = addJointLink(base, [0, 0, 0.163], [1, 0, 0, 0], [0, 0, 1],
      [["shoulder_0", "urblue"], ["shoulder_1", "black"], ["shoulder_2", "jointgray"]]);
    const j1 = addJointLink(j0.rot, [0, 0.138, 0], [S2, 0, S2, 0], [0, 1, 0],
      [["upperarm_0", "linkgray"], ["upperarm_1", "black"], ["upperarm_2", "jointgray"], ["upperarm_3", "urblue"]]);
    const j2 = addJointLink(j1.rot, [0, -0.131, 0.425], [1, 0, 0, 0], [0, 1, 0],
      [["forearm_0", "urblue"], ["forearm_1", "linkgray"], ["forearm_2", "black"], ["forearm_3", "jointgray"]]);
    const j3 = addJointLink(j2.rot, [0, 0, 0.392], [S2, 0, S2, 0], [0, 1, 0],
      [["wrist1_0", "black"], ["wrist1_1", "urblue"], ["wrist1_2", "jointgray"]]);
    const j4 = addJointLink(j3.rot, [0, 0.127, 0], [1, 0, 0, 0], [0, 0, 1],
      [["wrist2_0", "black"], ["wrist2_1", "urblue"], ["wrist2_2", "jointgray"]]);
    const j5 = addJointLink(j4.rot, [0, 0, 0.1], [1, 0, 0, 0], [0, 1, 0],
      [["wrist3", "linkgray"]]);
    const joints = [j0, j1, j2, j3, j4, j5];

    // Mount frame (payload body): suction uses attachment_site [0,0.1,0], others [0,0.16,0].
    const mount = new THREE.Group();
    mount.position.set(0, type === "suction" ? 0.1 : 0.16, 0);
    mount.quaternion.set(S2, 0, 0, -S2);
    j5.rot.add(mount);

    const toolOffset = sceneSpec.toolOffset || [0, 0, 0.06];
    const toolSite = new THREE.Group();
    toolSite.position.set(toolOffset[0], toolOffset[1], toolOffset[2]);
    mount.add(toolSite);

    const refs = {
      scene: scene,
      joints: joints,
      mount: mount,
      toolSite: toolSite,
      probe: null,
      cups: null,
      carton: null,
      blocks: null,
      particles: null,
      strokeMesh: null,
      traceInst: null,
    };

    if (type !== "suction" && type !== "light_painting") {
      const boxCol = type === "default" ? [0.95, 0.6, 0.25] : [0.14, 0.19, 0.23];
      addBox(mount, [0.045, 0.045, 0.06], null, boxCol, { roughness: 0.45 });
    }

    if (type === "inspection_gate") {
      const partOff = sceneSpec.partOffset;
      addBox(mount, [0.057, 0.014, 0.008], [0.075, 0, 0.09], [0.24, 0.31, 0.35]);
      addBox(mount, [0.054, 0.054, 0.010], partOff, [0.94, 0.94, 0.88], { roughness: 0.8 });
      const darkMat = new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.05, 0.12, 0.17]), roughness: 0.9 });
      const cellGeom = new THREE.BoxGeometry(0.012, 0.012, 0.001);
      sceneSpec.pattern.forEach(function (line, row) {
        for (let col = 0; col < line.length; col++) {
          if (line[col] === "1") {
            const cell = new THREE.Mesh(cellGeom, darkMat);
            cell.position.set(partOff[0] + (col - 3) * 0.012, partOff[1] + (row - 3) * 0.012, partOff[2] - 0.0105);
            mount.add(cell);
          }
        }
      });
      addBox(scene, [0.14, 0.15, 0.02], [-0.514, 0.0, 0.12], [0.17, 0.29, 0.33]);
      addBox(scene, [0.105, 0.055, 0.001], [-0.514, 0.0, 0.141], [0.30, 0.77, 0.79]);
    } else if (type === "light_painting") {
      const pen = sceneSpec.pen || 0.09;
      const rod = new THREE.Mesh(
        new THREE.CylinderGeometry(0.018, 0.018, pen, 18),
        new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.12, 0.12, 0.14]), roughness: 0.5 })
      );
      rod.rotation.x = Math.PI / 2;
      rod.position.set(0, 0, pen / 2 - 0.06);
      mount.add(rod);
      const lamp = new THREE.Mesh(
        new THREE.SphereGeometry(0.011, 14, 10),
        new THREE.MeshBasicMaterial({ color: 0xffd980 })
      );
      lamp.position.set(0, 0, pen - 0.06);
      mount.add(lamp);

      if (runData && runData.anim && runData.anim.strokePts) {
        const pts = runData.anim.strokePts;
        const glow = runData.anim.strokeGlow;
        const nSeg = Math.min(pts.length - 1, glow.length);
        const pos = new Float32Array(nSeg * 12); // 2 tris = 6 verts? use indexed 4 verts per seg
        const col = new Float32Array(nSeg * 12);
        const idx = new Uint16Array(nSeg * 6);
        const hw = 0.0048;
        const tmpCol = new THREE.Color();
        for (let k = 0; k < nSeg; k++) {
          const p0 = pts[k], p1 = pts[k + 1];
          let dy = p1[1] - p0[1];
          let dz = p1[2] - p0[2];
          const ln = Math.hypot(dy, dz) || 1;
          const ny = (-dz / ln) * hw;
          const nz = (dy / ln) * hw;
          const g = glow[k];
          tmpCol.setRGB(g, 0.62 * Math.pow(g, 1.5), 0.25 * Math.pow(g, 3.0), THREE.SRGBColorSpace);
          const v = k * 4;
          const o = v * 3;
          // 4 quad vertices in the vertical drawing plane facing +X camera
          pos[o] = p0[0]; pos[o + 1] = p0[1] - ny; pos[o + 2] = p0[2] - nz;
          pos[o + 3] = p0[0]; pos[o + 4] = p0[1] + ny; pos[o + 5] = p0[2] + nz;
          pos[o + 6] = p1[0]; pos[o + 7] = p1[1] - ny; pos[o + 8] = p1[2] - nz;
          pos[o + 9] = p1[0]; pos[o + 10] = p1[1] + ny; pos[o + 11] = p1[2] + nz;
          for (let j = 0; j < 4; j++) {
            col[o + j * 3] = tmpCol.r;
            col[o + j * 3 + 1] = tmpCol.g;
            col[o + j * 3 + 2] = tmpCol.b;
          }
          const io = k * 6;
          idx[io] = v; idx[io + 1] = v + 1; idx[io + 2] = v + 2;
          idx[io + 3] = v + 1; idx[io + 4] = v + 3; idx[io + 5] = v + 2;
        }
        const sg = new THREE.BufferGeometry();
        sg.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
        sg.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
        sg.setIndex(new THREE.Uint16BufferAttribute(idx, 1));
        sg.setDrawRange(0, 0);
        const sm = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
        const mesh = new THREE.Mesh(sg, sm);
        mesh.frustumCulled = false;
        scene.add(mesh);
        refs.strokeMesh = mesh;
      }
    } else if (type === "wobbling_probe") {
      const pp = sceneSpec.probePos;
      const plen = sceneSpec.probeLength;
      const probe = new THREE.Group();
      probe.position.set(pp[0], pp[1], pp[2]);
      mount.add(probe);
      const rod = new THREE.Mesh(
        new THREE.CylinderGeometry(0.007, 0.007, plen, 14),
        new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.89, 0.45, 0.15]), roughness: 0.4 })
      );
      rod.rotation.x = Math.PI / 2;
      rod.position.set(0, 0, plen / 2);
      probe.add(rod);
      const tip = new THREE.Mesh(
        new THREE.SphereGeometry(0.011, 14, 10),
        new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.96, 0.30, 0.13]), roughness: 0.35 })
      );
      tip.position.set(0, 0, plen);
      probe.add(tip);
      refs.probe = probe;

      const tPos = sceneSpec.target;
      const chMat = new THREE.MeshStandardMaterial({
        color: colorFromRGBA([0.12, 0.53, 0.54]),
        transparent: true,
        opacity: 0.8,
        roughness: 0.4,
      });
      const chY = new THREE.Mesh(new THREE.CylinderGeometry(0.0025, 0.0025, 0.11, 8), chMat);
      chY.position.set(tPos[0] + 0.016, tPos[1], tPos[2]);
      scene.add(chY);
      const chZ = new THREE.Mesh(new THREE.CylinderGeometry(0.0025, 0.0025, 0.11, 8), chMat);
      chZ.rotation.x = Math.PI / 2;
      chZ.position.set(tPos[0] + 0.016, tPos[1], tPos[2]);
      scene.add(chZ);
    } else if (type === "suction") {
      const bodyMat = new THREE.MeshStandardMaterial({
        color: colorFromRGBA([0.26, 0.31, 0.34]),
        roughness: 0.45,
        metalness: 0.35,
        side: THREE.DoubleSide,
      });
      mount.add(new THREE.Mesh(geoms.vgc10_body, bodyMat));
      addBox(mount, [0.054, 0.054, 0.004], [0, 0, sceneSpec.cupMountZ - 0.004], [0.49, 0.54, 0.56], { metalness: 0.4 });
      refs.cups = sceneSpec.cups.map(function (xy) {
        const cm = new THREE.MeshStandardMaterial({
          color: colorFromRGBA(sceneSpec.cupColor),
          roughness: 0.5,
          metalness: 0.1,
          side: THREE.DoubleSide,
        });
        const cup = new THREE.Mesh(geoms.vgc10_cup, cm);
        cup.position.set(xy[0], xy[1], sceneSpec.cupMountZ);
        mount.add(cup);
        return cm;
      });
      const cv = sceneSpec.conveyor;
      addBox(scene, [0.15, 0.15, 0.026], cv, [0.20, 0.25, 0.28]);
      for (const side of [-1, 1]) {
        addBox(scene, [0.004, 0.151, 0.022], [cv[0] + side * 0.146, cv[1], cv[2] + 0.007], [0.62, 0.67, 0.67]);
      }
      addBox(scene, [0.15, 0.15, 0.026], sceneSpec.shelf, [0.10, 0.41, 0.44]);

      const carton = new THREE.Group();
      addBox(carton, [0.087, 0.071, sceneSpec.halfHeight], sceneSpec.center, [0.83, 0.52, 0.24], { roughness: 0.75 });
      addBox(carton, [0.010, 0.0715, sceneSpec.halfHeight + 0.0005], sceneSpec.center, [0.93, 0.78, 0.54], { roughness: 0.7 });
      scene.add(carton);
      refs.carton = carton;
    } else if (type === "stack") {
      const tr = sceneSpec.tray;
      addBox(mount, [0.12, 0.112, 0.009], [tr[0], tr[1], tr[2] + 0.009], [0.16, 0.22, 0.26]);
      refs.blocks = sceneSpec.colors.map(function (rgba) {
        const blk = new THREE.Group();
        addBox(blk, [0.041, 0.041, sceneSpec.blockHeight / 2], null, rgba, { roughness: 0.5 });
        scene.add(blk);
        return blk;
      });
    } else if (type === "spill") {
      const cp = sceneSpec.cup;
      const r = sceneSpec.cupRadius;
      const h = sceneSpec.cupDepth;
      const th = sceneSpec.wallThickness;
      addBox(mount, [0.128, 0.093, 0.008], [0.098, 0, cp[2] + 0.008], [0.19, 0.24, 0.28]);
      const prof = [
        new THREE.Vector2(r + th, 0),
        new THREE.Vector2(r + th, -h),
        new THREE.Vector2(r + 0.8 * th, -h - 0.001),
        new THREE.Vector2(r + 0.2 * th, -h - 0.001),
        new THREE.Vector2(r, -h),
        new THREE.Vector2(r, 0),
      ];
      const glassGeom = new THREE.LatheGeometry(prof, 48);
      glassGeom.rotateX(Math.PI / 2);
      const glassMat = new THREE.MeshPhysicalMaterial({
        color: colorFromRGBA([0.62, 0.83, 0.87]),
        transparent: true,
        opacity: 0.30,
        roughness: 0.12,
        metalness: 0.05,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const glass = new THREE.Mesh(glassGeom, glassMat);
      glass.position.set(cp[0], cp[1], cp[2]);
      glass.renderOrder = 2;
      mount.add(glass);

      const n = sceneSpec._particleCount || 480;
      const sGeom = new THREE.SphereGeometry(sceneSpec.particleRadius, 8, 6);
      const sMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.22, metalness: 0.05 });
      const inst = new THREE.InstancedMesh(sGeom, sMat, n);
      inst.frustumCulled = false;
      const cTmp = new THREE.Color();
      for (let i = 0; i < n; i++) {
        cTmp.setRGB(0.04, 0.66 + 0.014 * (i % 4), 0.83, THREE.SRGBColorSpace);
        inst.setColorAt(i, cTmp);
      }
      if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
      inst.renderOrder = 1;
      scene.add(inst);
      refs.particles = inst;
    }

    // Reference path & markers (optional)
    const refPts = (runData && runData.reference) || sceneSpec.reference;
    if (refPts && refPts.length > 1) {
      const refInst = makeConnectorMesh(refPts.length - 1, 0.0036, [0.62, 0.62, 0.62]);
      for (let i = 0; i < refPts.length - 1; i++) setSegmentMatrix(refInst, i, refPts[i], refPts[i + 1]);
      refInst.count = refPts.length - 1;
      refInst.instanceMatrix.needsUpdate = true;
      scene.add(refInst);
    }
    if (sceneSpec.markers && sceneSpec.markers.length) {
      const mg = new THREE.SphereGeometry(0.014, 12, 10);
      const mm = new THREE.MeshStandardMaterial({ color: colorFromRGBA([0.1, 0.1, 0.1]), roughness: 0.5 });
      sceneSpec.markers.forEach(function (pt) {
        const sp = new THREE.Mesh(mg, mm);
        sp.position.set(pt[0], pt[1], pt[2]);
        scene.add(sp);
      });
    }
    if (sceneSpec.trace && runData && runData.anim && runData.anim.tool && runData.anim.tool.length > 1) {
      const tp = runData.anim.tool;
      const trInst = makeConnectorMesh(tp.length - 1, 0.0042, [0.15, 0.45, 0.85]);
      for (let i = 0; i < tp.length - 1; i++) setSegmentMatrix(trInst, i, tp[i], tp[i + 1]);
      trInst.instanceMatrix.needsUpdate = true;
      scene.add(trInst);
      refs.traceInst = trInst;
    }

    return refs;
  }

  // ------------------------------------------------------- pose application

  function findBracket(ts, t) {
    const n = ts.length;
    if (t <= ts[0]) return [0, 0, 0];
    if (t >= ts[n - 1]) return [n - 1, n - 1, 0];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (ts[mid] <= t) lo = mid; else hi = mid;
    }
    const f = (t - ts[lo]) / Math.max(1e-9, ts[hi] - ts[lo]);
    return [lo, hi, f];
  }

  const _qa = new THREE.Quaternion();
  const _qb = new THREE.Quaternion();
  const _cLow = new THREE.Color();
  const _cHigh = new THREE.Color();
  const _pMat = new THREE.Matrix4();

  function applyPose(rig, run, sceneSpec, t, particleBuf) {
    const anim = run.anim;
    const ts = anim.t;
    const [i0, i1, f] = findBracket(ts, t);
    const q0 = anim.q[i0], q1 = anim.q[i1];
    for (let j = 0; j < 6; j++) {
      rig.joints[j].rot.quaternion.setFromAxisAngle(rig.joints[j].axis, lerp(q0[j], q1[j], f));
    }
    if (rig.probe && q0.length > 6) {
      rig.probe.rotation.y = lerp(q0[6], q1[6], f);
    }
    if (rig.traceInst) {
      rig.traceInst.count = clamp(i0 + (f > 0.5 ? 1 : 0), 0, anim.tool.length - 1);
    }
    if (rig.carton && anim.carton) {
      const c0 = anim.carton[i0], c1 = anim.carton[i1];
      rig.carton.position.set(lerp(c0[0], c1[0], f), lerp(c0[1], c1[1], f), lerp(c0[2], c1[2], f));
      _qa.set(c0[4], c0[5], c0[6], c0[3]);
      _qb.set(c1[4], c1[5], c1[6], c1[3]);
      rig.carton.quaternion.slerpQuaternions(_qa, _qb, f);
    }
    if (rig.cups && anim.cupLoads) {
      const l0 = anim.cupLoads[i0], l1 = anim.cupLoads[i1];
      _cLow.setRGB(sceneSpec.cupColor[0], sceneSpec.cupColor[1], sceneSpec.cupColor[2], THREE.SRGBColorSpace);
      _cHigh.setRGB(sceneSpec.highLoadColor[0], sceneSpec.highLoadColor[1], sceneSpec.highLoadColor[2], THREE.SRGBColorSpace);
      for (let i = 0; i < rig.cups.length; i++) {
        const stress = clamp((lerp(l0[i], l1[i], f) - 0.60) / 0.40, 0, 1);
        rig.cups[i].color.copy(_cLow).lerp(_cHigh, stress);
      }
    }
    if (rig.blocks && anim.blocks) {
      for (let b = 0; b < rig.blocks.length; b++) {
        const b0 = anim.blocks[b][i0], b1 = anim.blocks[b][i1];
        rig.blocks[b].position.set(lerp(b0[0], b1[0], f), lerp(b0[1], b1[1], f), lerp(b0[2], b1[2], f));
        _qa.set(b0[4], b0[5], b0[6], b0[3]);
        _qb.set(b1[4], b1[5], b1[6], b1[3]);
        rig.blocks[b].quaternion.slerpQuaternions(_qa, _qb, f);
      }
    }
    if (rig.particles && particleBuf) {
      const count = particleBuf.count;
      const xyz = particleBuf.xyz;
      const o0 = i0 * count * 3;
      const o1 = i1 * count * 3;
      const e = _pMat.elements;
      e[0] = 1; e[1] = 0; e[2] = 0; e[3] = 0;
      e[4] = 0; e[5] = 1; e[6] = 0; e[7] = 0;
      e[8] = 0; e[9] = 0; e[10] = 1; e[11] = 0;
      e[15] = 1;
      for (let i = 0; i < count; i++) {
        const j = i * 3;
        e[12] = xyz[o0 + j] + (xyz[o1 + j] - xyz[o0 + j]) * f;
        e[13] = xyz[o0 + j + 1] + (xyz[o1 + j + 1] - xyz[o0 + j + 1]) * f;
        e[14] = xyz[o0 + j + 2] + (xyz[o1 + j + 2] - xyz[o0 + j + 2]) * f;
        rig.particles.setMatrixAt(i, _pMat);
      }
      rig.particles.instanceMatrix.needsUpdate = true;
    }
    if (rig.strokeMesh && anim.strokeT) {
      const st = anim.strokeT;
      let lo = 0, hi = st.length - 1;
      while (hi - lo > 1) {
        const m = (lo + hi) >> 1;
        if (st[m] <= t) lo = m; else hi = m;
      }
      const shown = t <= st[0] ? 0 : Math.min(lo, anim.strokeGlow.length);
      rig.strokeMesh.geometry.setDrawRange(0, shown * 6);
    }
  }

  // ------------------------------------------------ inspection blur capture

  function captureBlurInset(rig, run, sceneSpec) {
    const renderer = getRenderer();
    const poses = run.anim.exposurePoses;
    if (!poses || !poses.length) return null;
    const size = 256;
    renderer.setPixelRatio(1);
    renderer.setSize(size, size, false);
    renderer.setViewport(0, 0, size, size);
    renderer.setScissor(0, 0, size, size);

    const ip = sceneSpec.inspectionPos;
    const cam = sharedCamera;
    cam.fov = sceneSpec.inspectionFovy || 18;
    cam.aspect = 1;
    cam.up.set(0, 1, 0);
    cam.position.set(ip[0], ip[1], ip[2]);
    cam.lookAt(ip[0], ip[1], 0);
    cam.updateProjectionMatrix();

    const tmp = document.createElement("canvas");
    tmp.width = size;
    tmp.height = size;
    const tctx = tmp.getContext("2d", { willReadFrequently: true });
    const acc = new Float32Array(size * size * 4);
    for (let k = 0; k < poses.length; k++) {
      const q = poses[k];
      for (let j = 0; j < 6; j++) {
        rig.joints[j].rot.quaternion.setFromAxisAngle(rig.joints[j].axis, q[j]);
      }
      renderer.render(rig.scene, cam);
      tctx.drawImage(renderer.domElement, 0, 0, size, size);
      const data = tctx.getImageData(0, 0, size, size).data;
      for (let i = 0; i < data.length; i++) acc[i] += data[i];
    }
    const out = tctx.createImageData(size, size);
    const inv = 1 / poses.length;
    for (let i = 0; i < acc.length; i++) out.data[i] = Math.round(acc[i] * inv);
    tctx.putImageData(out, 0, 0);
    return tmp;
  }

  // ------------------------------------------------------------- HUD helper

  function drawSticker(ctx, text, x, y, bg, dpr) {
    ctx.save();
    ctx.font = Math.round(13 * dpr) + 'px system-ui, -apple-system, "Segoe UI", sans-serif';
    const padX = 9 * dpr;
    const h = 23 * dpr;
    const w = ctx.measureText(text).width + padX * 2;
    const r = 5 * dpr;
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + padX, y + h / 2 + 0.5 * dpr);
    ctx.restore();
    return w;
  }

  // ---------------------------------------------------------- public player

  function createPlayer(root, f, o) {
    const stage = document.createElement("div");
    stage.className = "vviz-stage";
    const canvas = document.createElement("canvas");
    canvas.className = "vviz-3d-canvas";
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", o.label || "Interactive 3D simulation");
    stage.appendChild(canvas);
    f.svg.parentNode.insertBefore(stage, f.svg);

    const caseCount = o.cases.length;
    const maxPanels = Math.max.apply(null, o.cases.map(function (c) { return c.runs.length; }));
    const isSingle = maxPanels === 1;
    canvas.style.aspectRatio = isSingle ? "16 / 9" : "32 / 9";
    if (isSingle) stage.style.maxWidth = "560px";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "Play";
    f.controls.appendChild(btn);

    const tabs = (o.tabs || []).map(function (name, i) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tab";
      b.textContent = name;
      b.addEventListener("click", function () { userPaused = true; pause(); select(i, false); });
      f.controls.appendChild(b);
      return b;
    });

    const range = document.createElement("input");
    range.type = "range";
    range.min = 0;
    range.max = 1000;
    range.value = 0;
    range.setAttribute("aria-label", o.rangeLabel || "Time");
    f.controls.appendChild(range);

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "vviz-reset";
    resetBtn.textContent = "Reset view";
    resetBtn.style.display = "none";
    f.controls.appendChild(resetBtn);

    let k = 0;
    let clock = 0;
    let playing = false;
    let userPaused = false;
    let visible = false;
    let lastTs = null;
    let ready = false;
    let dAz = 0, dEl = 0;
    let dragging = false, dragX = 0, dragY = 0;
    let geoms = null;
    let rigs = []; // rigs per panel of active case
    let particleBufs = []; // decoded particle buffers per panel of active case
    let blurCanvases = []; // cached motion-blur insets per panel
    const sceneSpec = o.scene || { type: "default", view: [[-0.36, -0.04, 0.32], 1.38, 24, -26] };
    const toolPosTmp = new THREE.Vector3();

    function caseDuration() {
      const runs = o.cases[k].runs;
      return Math.max.apply(null, runs.map(function (r) { return r.anim.t[r.anim.t.length - 1]; }));
    }

    function sizeCanvas() {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cssW = Math.max(200, Math.round(rect.width || (isSingle ? 560 : 680)));
      const cssH = Math.round(cssW * (isSingle ? 9 / 16 : 9 / 32));
      const w = Math.round(cssW * dpr);
      const h = Math.round(cssH * dpr);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      return { w: w, h: h, dpr: dpr };
    }

    function drawFrame() {
      const end = caseDuration();
      const t = clamp(clock, 0, end);
      range.value = Math.round((t / Math.max(1e-6, end)) * 1000);
      o.render(t, k);
      if (!ready || !rigs.length) return;

      const { w, h, dpr } = sizeCanvas();
      const runs = o.cases[k].runs;
      const nPanels = runs.length;
      const panelW = Math.floor(w / nPanels);
      const renderer = getRenderer();
      renderer.setPixelRatio(1);
      renderer.setSize(w, h, false);

      const baseView = sceneSpec.view;
      const lookat = baseView[0];
      const dist = baseView[1];
      const az = baseView[2] + dAz;
      const el = clamp(baseView[3] + dEl, -85, 85);

      for (let i = 0; i < nPanels; i++) {
        const rig = rigs[i];
        const run = runs[i];
        const x0 = i * panelW;
        const pw = i === nPanels - 1 ? w - x0 : panelW;
        applyPose(rig, run, sceneSpec, t, particleBufs[i]);

        // Main panel render
        setCameraFromView(sharedCamera, lookat, dist, az, el, pw / h, 45);
        renderer.setViewport(x0, 0, pw, h);
        renderer.setScissor(x0, 0, pw, h);
        renderer.render(rig.scene, sharedCamera);

        // Optional 3D closeup inset (spill, suction, stack, wobbling_probe)
        const insetKind = sceneSpec.inset;
        if (insetKind && (insetKind !== "wobbling_probe" || t > (run.anim.insetStart || 0))) {
          rig.scene.updateMatrixWorld(true);
          rig.toolSite.getWorldPosition(toolPosTmp);
          let ilook, idist, iaz, iel;
          if (insetKind === "spill") {
            const cp = sceneSpec.cup;
            const to = sceneSpec.toolOffset || [0, 0, 0.06];
            ilook = [toolPosTmp.x, toolPosTmp.y + cp[0], toolPosTmp.z + to[2] - cp[2] + 0.036];
            idist = 0.29; iaz = 20; iel = -20;
          } else if (insetKind === "suction") {
            ilook = [toolPosTmp.x, toolPosTmp.y, toolPosTmp.z + 0.025];
            idist = 0.53; iaz = 20; iel = -8;
          } else if (insetKind === "stack") {
            const tr = sceneSpec.tray;
            ilook = [toolPosTmp.x, toolPosTmp.y + tr[0], toolPosTmp.z];
            idist = 0.52; iaz = 25; iel = -53;
          } else {
            ilook = sceneSpec.target;
            idist = 0.19; iaz = 0; iel = -3;
          }
          const iw = Math.round(pw * 0.40);
          const ih = Math.round(h * 0.40);
          const margin = Math.max(4, Math.round(pw * 0.018));
          const ix = x0 + pw - iw - margin;
          const iy = h - ih - margin;
          setCameraFromView(sharedCamera, ilook, idist, iaz, iel, iw / ih, 45);
          renderer.setViewport(ix, iy, iw, ih);
          renderer.setScissor(ix, iy, iw, ih);
          renderer.render(rig.scene, sharedCamera);
        }
      }

      const ctx = canvas.getContext("2d");
      ctx.drawImage(renderer.domElement, 0, 0, w, h);

      // 2D HUD overlays & borders
      for (let i = 0; i < nPanels; i++) {
        const run = runs[i];
        const x0 = i * panelW;
        const pw = i === nPanels - 1 ? w - x0 : panelW;
        const margin = Math.max(6, Math.round(10 * dpr));

        // Panel divider for split-screen
        if (i > 0) {
          ctx.fillStyle = "rgba(35,49,60,0.45)";
          ctx.fillRect(x0, 0, Math.max(1, Math.round(dpr)), h);
        }

        // Closeup border frame
        const insetKind = sceneSpec.inset;
        if (insetKind && (insetKind !== "wobbling_probe" || t > (run.anim.insetStart || 0))) {
          const iw = Math.round(pw * 0.40);
          const ih = Math.round(h * 0.40);
          const m = Math.max(4, Math.round(pw * 0.018));
          ctx.strokeStyle = "#23313c";
          ctx.lineWidth = Math.max(1.5, 2 * dpr);
          ctx.strokeRect(x0 + pw - iw - m, m, iw, ih);
        }

        // Motion-blur capture inset for inspection_gate
        if (sceneSpec.type === "inspection_gate" && blurCanvases[i] && t >= (run.anim.captureTime || 0)) {
          const isize = Math.round(h * 0.43);
          const bx = x0 + pw - isize - margin;
          const by = margin;
          ctx.fillStyle = "#23313c";
          ctx.fillRect(bx - 2 * dpr, by - 2 * dpr, isize + 4 * dpr, isize + 4 * dpr);
          ctx.drawImage(blurCanvases[i], bx, by, isize, isize);
        }

        // Top-left label pill
        if (run.panelLabel) {
          const pillBg = nPanels === 1 ? BASE_COLOR : (i === 0 ? BASE_COLOR : LIMITED_COLOR);
          drawSticker(ctx, run.panelLabel, x0 + margin, margin, pillBg, dpr);
        }

        // Top-right controller tick counter
        if (sceneSpec.cycleTime && sceneSpec.totalTicks != null) {
          const tick = clamp(Math.floor(t / sceneSpec.cycleTime + 1e-6), 0, sceneSpec.totalTicks);
          const label = "Tick " + tick + " / " + sceneSpec.totalTicks;
          ctx.save();
          ctx.font = Math.round(13 * dpr) + 'px system-ui, -apple-system, "Segoe UI", sans-serif';
          const tw = ctx.measureText(label).width + 18 * dpr;
          ctx.restore();
          drawSticker(ctx, label, x0 + pw - tw - margin, margin, DARK_SLATE, dpr);
        }

        // Bottom-left final result badge at end of run
        if (run.result && t >= run.anim.t[run.anim.t.length - 1] - 0.02) {
          const text = run.result + "  |  " + run.duration.toFixed(2) + " s move";
          drawSticker(ctx, text, x0 + margin, h - Math.round(31 * dpr), DARK_SLATE, dpr);
        }
      }
    }

    async function buildCase(index) {
      if (!geoms) geoms = await loadMeshGeoms();
      const runs = o.cases[index].runs;
      const spec = Object.assign({}, sceneSpec);
      if (o.particles) spec._particleCount = o.particles.count;
      const builtRigs = [];
      const builtParticles = [];
      const builtBlurs = [];
      for (let i = 0; i < runs.length; i++) {
        const run = runs[i];
        const rig = buildSceneRig(geoms, spec, run);
        builtRigs.push(rig);
        if (o.particles && run.anim.particlesKey != null) {
          builtParticles.push(await decodeParticles(o, run.anim.particlesKey));
        } else {
          builtParticles.push(null);
        }
        if (spec.type === "inspection_gate") {
          builtBlurs.push(captureBlurInset(rig, run, spec));
        } else {
          builtBlurs.push(null);
        }
      }
      rigs = builtRigs;
      particleBufs = builtParticles;
      blurCanvases = builtBlurs;
      ready = true;
    }

    function select(i, autoKeep) {
      k = i;
      tabs.forEach(function (b, j) {
        b.classList.toggle("on", j === i);
        b.setAttribute("aria-pressed", j === i ? "true" : "false");
      });
      if (!autoKeep) clock = 0;
      ready = false;
      o.render(clamp(clock, 0, caseDuration()), k);
      buildCase(i).then(function () {
        if (k === i) drawFrame();
      }).catch(function (err) {
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#eee";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#333";
        ctx.font = "14px sans-serif";
        ctx.fillText("3D view error: " + err.message, 12, 24);
      });
    }

    function loop(ts) {
      if (!playing) return;
      if (lastTs != null) {
        clock += ((ts - lastTs) / 1000) * (o.slow || 0.5);
        const end = caseDuration();
        if (clock > end + 0.5) {
          clock = 0;
          if (caseCount > 1) select((k + 1) % caseCount, true);
        }
        drawFrame();
      }
      lastTs = ts;
      requestAnimationFrame(loop);
    }

    function play() {
      if (playing) return;
      if (clock >= caseDuration()) clock = 0;
      playing = true;
      lastTs = null;
      btn.textContent = "Pause";
      requestAnimationFrame(loop);
    }

    function pause() {
      playing = false;
      btn.textContent = "Play";
      drawFrame();
    }

    btn.addEventListener("click", function () {
      if (playing) { pause(); userPaused = true; } else { userPaused = false; play(); }
    });
    range.addEventListener("input", function () {
      if (playing) { pause(); userPaused = true; }
      clock = (range.value / 1000) * caseDuration();
      drawFrame();
    });
    resetBtn.addEventListener("click", function () {
      dAz = 0; dEl = 0;
      resetBtn.style.display = "none";
      drawFrame();
    });

    // Pointer-drag orbit (both panels stay synchronized; wheel scroll stays free)
    canvas.addEventListener("pointerdown", function (ev) {
      dragging = true;
      dragX = ev.clientX;
      dragY = ev.clientY;
      canvas.setPointerCapture(ev.pointerId);
    });
    canvas.addEventListener("pointermove", function (ev) {
      if (!dragging) return;
      const dx = ev.clientX - dragX;
      const dy = ev.clientY - dragY;
      dragX = ev.clientX;
      dragY = ev.clientY;
      dAz -= dx * 0.45;
      dEl -= dy * 0.35;
      resetBtn.style.display = "";
      drawFrame();
    });
    function endDrag() { dragging = false; }
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("dblclick", function () {
      dAz = 0; dEl = 0;
      resetBtn.style.display = "none";
      drawFrame();
    });

    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting;
        if (visible && !userPaused && !REDUCED) play();
        else if (!visible && playing) pause();
      }, { threshold: 0.35 }).observe(root);
    }
    window.addEventListener("resize", function () { if (ready) drawFrame(); });

    if (REDUCED) clock = caseDuration();
    select(0, true);
  }

  window.VEGAM_VIZ_3D = { createPlayer: createPlayer };
})();
