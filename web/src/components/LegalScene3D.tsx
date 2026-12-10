import { useEffect, useRef } from 'react'
import * as THREE from 'three'

export type SceneMode = 'home' | 'dataset' | 'judge' | 'contract' | 'chat'

const CAMERA_TARGETS: Record<SceneMode, { pos: [number, number, number]; look: [number, number, number]; rootX: number; scale: number }> = {
  home: { pos: [0, 0.25, 8.2], look: [0, 0, 0], rootX: 2.55, scale: 0.86 },
  dataset: { pos: [-2.6, 1.4, 10.0], look: [0, 0, 0], rootX: 2.4, scale: 0.85 },
  judge: { pos: [2.2, 0.6, 9.2], look: [0, 0.1, 0], rootX: 2.6, scale: 0.88 },
  contract: { pos: [0.4, 2.8, 10.2], look: [0, -0.2, 0], rootX: 0, scale: 0.82 },
  chat: { pos: [-1.4, -0.4, 10.4], look: [0, 0, 0], rootX: 2.2, scale: 0.8 },
}

function makeCircleTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 64
  c.height = 64
  const ctx = c.getContext('2d')!
  const grad = ctx.createRadialGradient(32, 32, 2, 32, 32, 30)
  grad.addColorStop(0, 'rgba(255,255,255,1)')
  grad.addColorStop(0.45, 'rgba(255,255,255,0.85)')
  grad.addColorStop(1, 'rgba(255,255,255,0)')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 64, 64)
  return new THREE.CanvasTexture(c)
}

export default function LegalScene3D({ mode, theme = 'dark' }: { mode: SceneMode; theme?: 'dark' | 'light' }) {
  const hostRef = useRef<HTMLDivElement>(null)
  const modeRef = useRef<SceneMode>(mode)
  modeRef.current = mode
  const themeRef = useRef<'dark' | 'light'>(theme)
  themeRef.current = theme

  useEffect(() => {
    const container = hostRef.current
    if (!container) return

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
    } catch {
      return
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(container.clientWidth, container.clientHeight)
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.15
    container.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2(0x09090b, 0.038)

    const camera = new THREE.PerspectiveCamera(46, container.clientWidth / container.clientHeight, 0.1, 100)
    camera.position.set(0, 0.25, 8.2)

    // Lighting — warm champagne-gold key + cool silver rim
    const ambLight = new THREE.AmbientLight(0xffffff, 0.75)
    scene.add(ambLight)
    const goldLight = new THREE.PointLight(0xf5c869, 48, 26)
    goldLight.position.set(4.5, 5.0, 5.5)
    scene.add(goldLight)

    const silverLight = new THREE.PointLight(0xcbd5e1, 30, 22)
    silverLight.position.set(-5.0, -2.5, 4.0)
    scene.add(silverLight)

    const rimLight = new THREE.DirectionalLight(0xfef3c7, 1.0)
    rimLight.position.set(0, 6, -6)
    scene.add(rimLight)

    const root = new THREE.Group()
    scene.add(root)

    // Materials — refined brushed champagne gold & obsidian-silver
    const goldMat = new THREE.MeshStandardMaterial({
      color: 0xd4af37,
      metalness: 0.88,
      roughness: 0.22,
      emissive: 0x3b2a08,
      emissiveIntensity: 0.38,
    })
    const wireMat = new THREE.MeshStandardMaterial({
      color: 0xd4af37,
      metalness: 0.5,
      roughness: 0.25,
      emissive: 0x7c5e10,
      emissiveIntensity: 0.45,
      wireframe: true,
      transparent: true,
      opacity: 0.2,
    })
    const ringMat = new THREE.MeshBasicMaterial({ color: 0xe4e4e7, transparent: true, opacity: 0.14 })
    const goldRingMat = new THREE.MeshBasicMaterial({ color: 0xd4af37, transparent: true, opacity: 0.3 })

    // 1. Central 3D Golden Scales of Justice sculpture
    const scales = new THREE.Group()
    root.add(scales)

    const baseRing = new THREE.Mesh(new THREE.CylinderGeometry(0.95, 1.15, 0.16, 48), goldMat)
    baseRing.position.y = -1.65
    scales.add(baseRing)

    const baseGlow = new THREE.Mesh(new THREE.TorusGeometry(1.18, 0.022, 12, 64), goldRingMat)
    baseGlow.rotation.x = Math.PI / 2
    baseGlow.position.y = -1.72
    scales.add(baseGlow)

    const pillar = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.13, 3.1, 24), goldMat)
    pillar.position.y = -0.1
    scales.add(pillar)

    const finial = new THREE.Mesh(new THREE.OctahedronGeometry(0.22, 0), goldMat)
    finial.position.y = 1.62
    scales.add(finial)

    const beamGroup = new THREE.Group()
    beamGroup.position.y = 1.28
    scales.add(beamGroup)

    const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 3.2, 16), goldMat)
    beam.rotation.z = Math.PI / 2
    beamGroup.add(beam)

    function makePan(x: number) {
      const g = new THREE.Group()
      g.position.set(x, 0, 0)
      for (let i = 0; i < 3; i++) {
        const a = (i / 3) * Math.PI * 2
        const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 1.32, 8), goldMat)
        rod.position.set(Math.cos(a) * 0.24, -0.62, Math.sin(a) * 0.24)
        rod.rotation.z = Math.cos(a) * 0.35
        rod.rotation.x = -Math.sin(a) * 0.35
        g.add(rod)
      }
      const pan = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.24, 0.14, 32), goldMat)
      pan.position.y = -1.25
      g.add(pan)

      const orb = new THREE.Mesh(
        new THREE.IcosahedronGeometry(0.16, 1),
        new THREE.MeshBasicMaterial({ color: x < 0 ? 0xe4e4e7 : 0xf5c869, wireframe: true, transparent: true, opacity: 0.72 }),
      )
      orb.position.y = -0.96
      g.add(orb)
      return { g, orb }
    }

    const leftPan = makePan(-1.45)
    const rightPan = makePan(1.45)
    beamGroup.add(leftPan.g, rightPan.g)

    // 2. Three Gyroscopic Orbital Rings + Wireframe Cage
    const ringsGroup = new THREE.Group()
    root.add(ringsGroup)

    const ring1 = new THREE.Mesh(new THREE.TorusGeometry(2.65, 0.012, 12, 100), goldRingMat)
    ring1.rotation.set(Math.PI * 0.38, Math.PI * 0.12, 0)
    ringsGroup.add(ring1)

    const ring2 = new THREE.Mesh(new THREE.TorusGeometry(3.25, 0.01, 12, 100), ringMat)
    ring2.rotation.set(-Math.PI * 0.28, Math.PI * 0.32, 0.4)
    ringsGroup.add(ring2)

    const ring3 = new THREE.Mesh(new THREE.TorusGeometry(3.85, 0.009, 12, 100), goldRingMat)
    ring3.rotation.set(Math.PI * 0.16, -Math.PI * 0.22, 0.9)
    ringsGroup.add(ring3)

    const cage = new THREE.Mesh(new THREE.IcosahedronGeometry(2.25, 1), wireMat)
    root.add(cage)

    // 3. 160-Node Connected Knowledge Graph Constellation
    const graphGroup = new THREE.Group()
    root.add(graphGroup)

    const NODE_COUNT = 160
    const nodePositions: THREE.Vector3[] = []
    const nodeColors = new Float32Array(NODE_COUNT * 3)
    const posArr = new Float32Array(NODE_COUNT * 3)
    const cGold = new THREE.Color(0xf5c869)
    const cWarm = new THREE.Color(0xd4af37)
    const cSilver = new THREE.Color(0xd4d4d8)

    for (let i = 0; i < NODE_COUNT; i++) {
      const u = (i + 0.5) / NODE_COUNT
      const phi = Math.acos(1 - 2 * u)
      const theta = Math.PI * (1 + Math.sqrt(5)) * i
      const rad = 3.4 + ((i * 37) % 28) * 0.1
      const v = new THREE.Vector3(
        rad * Math.sin(phi) * Math.cos(theta),
        rad * Math.cos(phi) * 0.78,
        rad * Math.sin(phi) * Math.sin(theta),
      )
      nodePositions.push(v)
      posArr[i * 3] = v.x
      posArr[i * 3 + 1] = v.y
      posArr[i * 3 + 2] = v.z

      const col = i % 3 === 0 ? cGold : i % 3 === 1 ? cSilver : cWarm
      nodeColors[i * 3] = col.r
      nodeColors[i * 3 + 1] = col.g
      nodeColors[i * 3 + 2] = col.b
    }

    const dotTex = makeCircleTexture()

    const nodeGeo = new THREE.BufferGeometry()
    nodeGeo.setAttribute('position', new THREE.BufferAttribute(posArr, 3))
    nodeGeo.setAttribute('color', new THREE.BufferAttribute(nodeColors, 3))
    const nodeMat = new THREE.PointsMaterial({
      size: 0.14,
      map: dotTex,
      alphaTest: 0.04,
      vertexColors: true,
      transparent: true,
      opacity: 0.88,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
    graphGroup.add(new THREE.Points(nodeGeo, nodeMat))

    const edgeVerts: number[] = []
    for (let i = 0; i < NODE_COUNT; i++) {
      let links = 0
      for (let j = i + 1; j < NODE_COUNT && links < 3; j++) {
        if (nodePositions[i].distanceTo(nodePositions[j]) < 1.85) {
          edgeVerts.push(
            nodePositions[i].x, nodePositions[i].y, nodePositions[i].z,
            nodePositions[j].x, nodePositions[j].y, nodePositions[j].z,
          )
          links++
        }
      }
    }
    const edgeGeo = new THREE.BufferGeometry()
    edgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(edgeVerts, 3))
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0xd4af37,
      transparent: true,
      opacity: 0.16,
      blending: THREE.AdditiveBlending,
    })
    graphGroup.add(new THREE.LineSegments(edgeGeo, edgeMat))

    // 4. Ambient Starfield Dust
    const DUST = 380
    const dustPos = new Float32Array(DUST * 3)
    for (let i = 0; i < DUST; i++) {
      dustPos[i * 3] = (Math.random() - 0.5) * 26
      dustPos[i * 3 + 1] = (Math.random() - 0.5) * 18
      dustPos[i * 3 + 2] = (Math.random() - 0.5) * 20
    }
    const dustGeo = new THREE.BufferGeometry()
    dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3))
    const dustMat = new THREE.PointsMaterial({
      color: 0xfef3c7,
      size: 0.065,
      map: dotTex,
      alphaTest: 0.04,
      transparent: true,
      opacity: 0.45,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
    const dust = new THREE.Points(dustGeo, dustMat)
    scene.add(dust)

    // Mouse & Scroll tracking
    const mouse = { x: 0, y: 0, tx: 0, ty: 0 }
    const onPointerMove = (e: PointerEvent) => {
      mouse.tx = (e.clientX / window.innerWidth - 0.5) * 2
      mouse.ty = (e.clientY / window.innerHeight - 0.5) * 2
    }
    window.addEventListener('pointermove', onPointerMove, { passive: true })

    let scrollY = 0
    const onScroll = () => { scrollY = window.scrollY || 0 }
    window.addEventListener('scroll', onScroll, { passive: true })

    const onResize = () => {
      if (!container.clientWidth || !container.clientHeight) return
      camera.aspect = container.clientWidth / container.clientHeight
      camera.updateProjectionMatrix()
      renderer.setSize(container.clientWidth, container.clientHeight)
    }
    const ro = new ResizeObserver(onResize)
    ro.observe(container)

    const targetVec = new THREE.Vector3()
    const lookVec = new THREE.Vector3()
    const curLook = new THREE.Vector3(0.8, 0.05, 0)
    const clock = new THREE.Clock()
    let raf = 0

    const animate = () => {
      raf = requestAnimationFrame(animate)
      const t = clock.getElapsedTime()
      const isLight = themeRef.current === 'light'

      // Dynamically adapt Three.js fog, materials & blending for Light vs Dark mode
      if (scene.fog instanceof THREE.FogExp2) {
        scene.fog.color.setHex(isLight ? 0xfaf8f4 : 0x09090b)
      }
      ambLight.intensity = isLight ? 1.55 : 0.65
      goldMat.color.setHex(isLight ? 0xd6b050 : 0xd4af37)
      goldMat.metalness = isLight ? 0.58 : 0.88
      goldMat.roughness = isLight ? 0.3 : 0.22
      goldMat.emissive.setHex(isLight ? 0x6b4f12 : 0x3b2a08)
      goldMat.emissiveIntensity = isLight ? 0.42 : 0.38
      goldRingMat.color.setHex(isLight ? 0xb58d2a : 0xd4af37)
      goldRingMat.opacity = isLight ? 0.28 : 0.3
      ringMat.color.setHex(isLight ? 0xa1a1aa : 0xe4e4e7)
      ringMat.opacity = isLight ? 0.18 : 0.14
      edgeMat.color.setHex(isLight ? 0xb58d2a : 0xd4af37)
      edgeMat.opacity = isLight ? 0.18 : 0.16
      edgeMat.blending = isLight ? THREE.NormalBlending : THREE.AdditiveBlending
      nodeMat.blending = isLight ? THREE.NormalBlending : THREE.AdditiveBlending
      nodeMat.opacity = isLight ? 0.72 : 0.88
      dustMat.color.setHex(isLight ? 0xb58d2a : 0xfef3c7)
      dustMat.blending = isLight ? THREE.NormalBlending : THREE.AdditiveBlending
      dustMat.opacity = isLight ? 0.35 : 0.45

      mouse.x += (mouse.tx - mouse.x) * 0.045
      mouse.y += (mouse.ty - mouse.y) * 0.045

      const cfg = CAMERA_TARGETS[modeRef.current]
      const scrollFactor = modeRef.current === 'home' ? Math.min(scrollY / 520, 1) : 0

      // Fade the 3D canvas down smoothly as user scrolls past the hero so metrics & cards stay spotless
      if (modeRef.current === 'home') {
        const baseOp = isLight ? 0.88 : 0.92
        const scrolledOp = isLight ? 0.16 : 0.22
        container.style.opacity = String(baseOp - scrollFactor * (baseOp - scrolledOp))
      } else {
        container.style.opacity = isLight ? '0.14' : '0.24'
      }

      targetVec.set(
        cfg.pos[0] + mouse.x * 0.7,
        cfg.pos[1] - mouse.y * 0.45 - scrollFactor * 0.8,
        cfg.pos[2] + scrollFactor * 2.0,
      )
      camera.position.lerp(targetVec, 0.045)

      // Shift the 3D Scales cleanly onto the right half of the screen away from left hero text
      const wantRootX = cfg.rootX * (1 - scrollFactor * 0.35)
      root.position.x += (wantRootX - root.position.x) * 0.05

      lookVec.set(cfg.look[0], cfg.look[1] - scrollFactor * 0.2, cfg.look[2])
      curLook.lerp(lookVec, 0.05)
      camera.lookAt(curLook)

      scales.rotation.y = Math.sin(t * 0.28) * 0.35 + mouse.x * 0.15
      const tilt = Math.sin(t * 0.9) * 0.065
      beamGroup.rotation.z = tilt
      leftPan.g.rotation.z = -tilt
      rightPan.g.rotation.z = -tilt
      leftPan.orb.rotation.y = t * 0.9
      rightPan.orb.rotation.y = -t * 0.9
      finial.rotation.y = t * 0.6

      ring1.rotation.z = t * 0.14
      ring2.rotation.x = -Math.PI * 0.28 + t * 0.11
      ring3.rotation.y = -Math.PI * 0.22 - t * 0.09
      cage.rotation.y = -t * 0.08
      cage.rotation.x = t * 0.05

      graphGroup.rotation.y = t * 0.055 + scrollFactor * 0.4
      graphGroup.rotation.x = Math.sin(t * 0.15) * 0.08
      dust.rotation.y = -t * 0.02

      const s = root.scale.x + (cfg.scale - root.scale.x) * 0.04
      root.scale.setScalar(s)

      renderer.render(scene, camera)
    }
    animate()

    return () => {
      cancelAnimationFrame(raf)
      ro.disconnect()
      window.removeEventListener('pointermove', onPointerMove)
      window.removeEventListener('scroll', onScroll)
      dotTex.dispose()
      renderer.dispose()
      if (renderer.domElement.parentNode === container) container.removeChild(renderer.domElement)
    }
  }, [])

  return (
    <div
      ref={hostRef}
      className={`scene-3d-bg ${mode === 'home' ? 'is-hero' : 'is-subtle'}`}
      aria-hidden="true"
    />
  )
}
