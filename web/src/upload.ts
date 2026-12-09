import { type Job, getJob, listJobs, uploadVideo } from './api';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const form = $<HTMLFormElement>('upload-form');
const fileInput = $<HTMLInputElement>('file');
const drop = $<HTMLLabelElement>('drop');
const dropText = $<HTMLSpanElement>('drop-text');
const nameInput = $<HTMLInputElement>('name');
const submit = $<HTMLButtonElement>('submit');
const progress = $<HTMLProgressElement>('progress');
const message = $<HTMLParagraphElement>('message');
const jobList = $<HTMLUListElement>('jobs');

let file: File | null = null;

function setFile(f: File | undefined) {
    if (!f) return;
    file = f;
    dropText.textContent = `${f.name} (${(f.size / 1e6).toFixed(0)} MB)`;
    if (!nameInput.value) nameInput.value = f.name.replace(/\.[^.]+$/, '');
    submit.disabled = false;
}

fileInput.addEventListener('change', () => setFile(fileInput.files?.[0]));
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    setFile(e.dataTransfer?.files[0]);
});

form.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!file) return;
    submit.disabled = true;
    progress.hidden = false;
    message.textContent = 'Uploading…';
    try {
        const id = await uploadVideo(file, nameInput.value, (f) => { progress.value = f; });
        message.textContent = 'Uploaded. Processing usually takes 20–60 minutes; this page updates automatically.';
        file = null;
        form.reset();
        dropText.innerHTML = 'Drop a video here or <u>choose a file</u>';
        await refresh();
        watch(id);
    } catch (err) {
        message.textContent = String(err);
        submit.disabled = false;
    } finally {
        progress.hidden = true;
        progress.value = 0;
    }
});

function renderJob(job: Job): HTMLLIElement {
    const li = document.createElement('li');
    li.dataset.id = job.id;
    const title = document.createElement(job.status === 'done' ? 'a' : 'span');
    title.className = 'job-name';
    title.textContent = job.name || job.id;
    if (title instanceof HTMLAnchorElement) title.href = `viewer.html?id=${job.id}`;
    const badge = document.createElement('span');
    badge.className = `badge ${job.status}`;
    badge.textContent = job.status === 'failed' ? 'Failed' : job.stage_label;
    li.append(title);
    if (job.status !== 'done' && job.preview_ready) {
        const preview = document.createElement('a');
        preview.className = 'badge preview';
        preview.href = `viewer.html?id=${job.id}&variant=preview`;
        preview.textContent = 'Instant preview';
        li.append(preview);
    }
    li.append(badge);
    if (job.error) {
        const err = document.createElement('p');
        err.className = 'error';
        err.textContent = job.error;
        li.append(err);
    }
    return li;
}

async function refresh() {
    try {
        const jobs = await listJobs();
        jobList.replaceChildren(...(jobs.length ? jobs.map(renderJob) : [Object.assign(document.createElement('li'), { className: 'muted', textContent: 'No tours yet.' })]));
        jobs.filter(j => j.status === 'queued' || j.status === 'running').forEach(j => watch(j.id));
    } catch (err) {
        jobList.innerHTML = '';
        jobList.append(Object.assign(document.createElement('li'), { className: 'error', textContent: String(err) }));
    }
}

const watching = new Set<string>();
function watch(id: string) {
    if (watching.has(id)) return;
    watching.add(id);
    const timer = setInterval(async () => {
        try {
            const job = await getJob(id);
            jobList.querySelector(`li[data-id="${id}"]`)?.replaceWith(renderJob(job));
            if (job.status === 'done' || job.status === 'failed') {
                clearInterval(timer);
                watching.delete(id);
            }
        } catch { /* transient; keep polling */ }
    }, 5000);
}

refresh();
