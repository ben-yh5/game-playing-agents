// The in-browser sim server's worker: messages in and out as with the websocket.
import { LocalServer } from './server';

const server = new LocalServer((o) => postMessage(o));
onmessage = (e) => server.handle(e.data);
