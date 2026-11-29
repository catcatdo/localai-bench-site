export interface Choice { value:string; label:string }
export default function Field({label,value,options,change,id}:{label:string;value:string;options:Choice[];change:(v:string)=>void;id:string}){
 return <label class="field" for={id}><span>{label}</span><select id={id} value={value} onChange={e=>change(e.currentTarget.value)}>{options.map(o=><option key={o.value} value={o.value} selected={o.value===value}>{o.label}</option>)}</select></label>;
}
