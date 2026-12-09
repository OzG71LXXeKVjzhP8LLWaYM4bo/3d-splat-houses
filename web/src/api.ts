export const API_URL: string = (import.meta.env.VITE_API_URL ?? '').replace(/\/$/, '');

export type JobStatus = 'queued' | 'running' | 'done' | 'failed';

export interface Job {
    id: string;
    name: string;
    status: JobStatus;
    stage: string;
    stage_label: string;
    error?: string;
    frames?: number;
    used_method?: string;
    preview_ready?: boolean;  // 3DCT instant preview available (preview.sog)
    preview_error?: string;
    created_at: number;
    updated_at: number;
}

export interface SceneMeta {
    antialiased?: boolean;
    up: [number, number, number];
    center: [number, number, number];
    start: { position: [number, number, number]; forward: [number, number, number] };
    cameras: [number, number, number][];
}

function requireApi(): string {
    if (!API_URL) throw new Error('VITE_API_URL is not set. Copy web/.env.example to web/.env.');
    return API_URL;
}

async function getJson<T>(path: string): Promise<T> {
    const res = await fetch(`${requireApi()}${path}`);
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    return res.json() as Promise<T>;
}

export const listJobs = () => getJson<Job[]>('/jobs');
export const getJob = (id: string) => getJson<Job>(`/jobs/${id}`);
export type SceneFile = 'scene.sog' | 'preview.sog' | 'meta.json';
export const sceneUrl = (id: string, file: SceneFile = 'scene.sog') => `${requireApi()}/scenes/${id}/${file}`;

export async function getMeta(id: string): Promise<SceneMeta | null> {
    const res = await fetch(sceneUrl(id, 'meta.json'));
    return res.ok ? res.json() : null;
}

/** Upload with progress (fetch has no upload progress events). */
export function uploadVideo(file: File, name: string, onProgress: (fraction: number) => void): Promise<string> {
    const url = `${requireApi()}/jobs?name=${encodeURIComponent(name)}`;
    return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', url);
        xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total);
        xhr.onload = () => {
            if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText).id);
            else reject(new Error(`Upload failed (${xhr.status}): ${xhr.responseText}`));
        };
        xhr.onerror = () => reject(new Error('Upload failed: network error'));
        const form = new FormData();
        form.append('video', file);
        xhr.send(form);
    });
}
