import * as pc from 'playcanvas';
// @ts-expect-error: the engine's bundled scripts ship without type declarations
import { CameraControls } from 'playcanvas/scripts/esm/camera-controls.mjs';
import { type SceneMeta, getJob, getMeta, sceneUrl } from './api';

const params = new URLSearchParams(location.search);
const jobId = params.get('id');
const directUrl = params.get('url'); // e.g. ?url=https://.../scene.ply for testing without a backend
const isPreview = params.get('variant') === 'preview'; // 3DCT feed-forward preview

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const loading = $<HTMLDivElement>('loading');
const loadingText = $<HTMLParagraphElement>('loading-text');
const hint = $<HTMLParagraphElement>('hint');

// ---------------------------------------------------------------- app

const canvas = $<HTMLCanvasElement>('canvas');
const app = new pc.Application(canvas, {
    mouse: new pc.Mouse(canvas),
    touch: new pc.TouchDevice(canvas),
    keyboard: new pc.Keyboard(window),
    graphicsDeviceOptions: { antialias: false }
});
app.setCanvasFillMode(pc.FILLMODE_FILL_WINDOW);
app.setCanvasResolution(pc.RESOLUTION_AUTO);
window.addEventListener('resize', () => app.resizeCanvas());
app.start();

const camera = new pc.Entity('camera');
camera.addComponent('camera', { clearColor: new pc.Color(0.08, 0.08, 0.1), fov: 70, nearClip: 0.02, farClip: 500 });
camera.addComponent('script');
app.root.addChild(camera);
const controls = camera.script!.create(CameraControls, {
    properties: { moveSpeed: 1.5, moveFastSpeed: 4, moveSlowSpeed: 0.5, rotateSpeed: 0.25, mobileInputLayout: 'touch-touch' }
}) as any;

const house = new pc.Entity('house');
app.root.addChild(house);

// ---------------------------------------------------------------- orientation

/** Rotation that maps the scene's "up" (from camera poses) onto +Y. */
function upRotation(up: pc.Vec3): pc.Quat {
    const target = pc.Vec3.UP;
    const dot = pc.math.clamp(up.dot(target), -1, 1);
    if (dot < -0.9999) return new pc.Quat().setFromAxisAngle(pc.Vec3.RIGHT, 180);
    const axis = new pc.Vec3().cross(up, target);
    if (axis.length() < 1e-6) return new pc.Quat();
    return new pc.Quat().setFromAxisAngle(axis.normalize(), Math.acos(dot) * pc.math.RAD_TO_DEG);
}

interface Views { walk: { position: pc.Vec3; focus: pc.Vec3 }; orbit: { position: pc.Vec3; focus: pc.Vec3 } }
let views: Views;

function viewsFromMeta(meta: SceneMeta): Views {
    const rot = upRotation(new pc.Vec3(...meta.up).normalize());
    house.setLocalRotation(rot);
    const xf = (v: number[]) => rot.transformVector(new pc.Vec3(v[0], v[1], v[2]));

    const start = xf(meta.start.position);
    const forward = xf(meta.start.forward);
    forward.y = 0; // look level, not at the floor
    if (forward.length() < 1e-3) forward.set(0, 0, -1);
    forward.normalize();

    // Overview: above and behind the area the camera covered.
    const cams = meta.cameras.map(xf);
    const center = xf(meta.center);
    const radius = Math.max(1, ...cams.map(c => c.distance(center)));
    return {
        walk: { position: start, focus: start.clone().add(forward) },
        orbit: { position: center.clone().add(new pc.Vec3(0, radius * 1.2, radius * 1.6)), focus: center }
    };
}

function viewsFromBounds(aabb: pc.BoundingBox): Views {
    // Standard 3DGS PLYs are y-down: flip so the scene is upright.
    house.setLocalEulerAngles(0, 0, 180);
    const center = house.getWorldTransform().transformPoint(aabb.center);
    const r = Math.max(aabb.halfExtents.length(), 1);
    return {
        walk: { position: center.clone(), focus: center.clone().add(new pc.Vec3(0, 0, -1)) },
        orbit: { position: center.clone().add(new pc.Vec3(0, r * 0.5, r * 1.2)), focus: center }
    };
}

// ---------------------------------------------------------------- modes

type Mode = 'walk' | 'orbit';
let mode: Mode = 'walk';
const hints: Record<Mode, string> = {
    walk: 'WASD / arrows to move · drag to look · Shift = faster · on touch: drag to look, two fingers to move',
    orbit: 'Drag to orbit · right-drag or Shift-drag to pan · scroll / pinch to zoom'
};

function setMode(next: Mode, jump = true) {
    mode = next;
    controls.enableOrbit = next === 'orbit';
    controls.enableFly = true; // WASD still works in overview
    $('mode-walk').classList.toggle('active', next === 'walk');
    $('mode-orbit').classList.toggle('active', next === 'orbit');
    hint.textContent = hints[next];
    if (jump && views) controls.reset(views[next].focus, views[next].position);
}

$('mode-walk').addEventListener('click', () => setMode('walk'));
$('mode-orbit').addEventListener('click', () => setMode('orbit'));
$('reset').addEventListener('click', () => setMode(mode));
$('fullscreen').addEventListener('click', () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen?.();
});
$('share').addEventListener('click', async () => {
    const btn = $<HTMLButtonElement>('share');
    try {
        if (navigator.share) await navigator.share({ title: document.title, url: location.href });
        else {
            await navigator.clipboard.writeText(location.href);
            btn.textContent = 'Link copied';
            setTimeout(() => { btn.textContent = 'Share'; }, 2000);
        }
    } catch { /* user cancelled */ }
});

// ---------------------------------------------------------------- load

async function load() {
    if (!jobId && !directUrl) throw new Error('No tour selected. Open a tour from the home page.');
    const url = directUrl ?? sceneUrl(jobId!, isPreview ? 'preview.sog' : 'scene.sog');
    const meta = jobId ? await getMeta(jobId) : null;

    const asset = new pc.Asset('house', 'gsplat', { url });
    asset.on('progress', (received: number, total: number) => {
        if (total) loadingText.textContent = `Loading tour… ${Math.round((received / total) * 100)}%`;
    });
    await new Promise<void>((resolve, reject) => {
        asset.once('load', () => resolve());
        asset.once('error', (err: unknown) => reject(new Error(`Could not load the splat: ${err}`)));
        app.assets.add(asset);
        app.assets.load(asset);
    });

    const resource = asset.resource as pc.GSplatResourceBase;
    if (meta?.antialiased && !isPreview) resource.antiAlias = true; // 3DCT renders without AA
    house.addComponent('gsplat', { asset });

    views = meta ? viewsFromMeta(meta) : viewsFromBounds(resource.aabb);
    setMode(meta ? 'walk' : 'orbit');
    loading.hidden = true;
    if (isPreview && jobId) watchForFullTour(jobId);
}

/** In preview mode, offer the full tour as soon as training finishes. */
function watchForFullTour(id: string) {
    const banner = $<HTMLDivElement>('banner');
    const link = $<HTMLAnchorElement>('banner-full');
    banner.hidden = false;
    link.href = `viewer.html?id=${id}`;
    const check = async () => {
        try {
            const job = await getJob(id);
            if (job.status === 'done') {
                banner.querySelector('span')!.textContent = 'The full-quality tour is ready.';
                link.hidden = false;
                return;
            }
            if (job.status === 'failed') {
                banner.querySelector('span')!.textContent = 'Instant preview: full processing failed.';
                return;
            }
        } catch { /* transient */ }
        setTimeout(check, 10000);
    };
    check();
}

load().catch((err) => {
    loadingText.textContent = String(err.message ?? err);
    loading.classList.add('error');
});
