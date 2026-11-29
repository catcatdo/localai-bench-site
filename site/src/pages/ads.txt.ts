export function GET(){return new Response((import.meta.env.PUBLIC_ADS_TXT||'# Publisher advertising accounts will be listed here when active.')+'\n',{headers:{'Content-Type':'text/plain'}})}
