const scores = [
 [
  "GPT-6 Luna",
  72.6,
  57.8,
  26.2,
  44.9,
  57.9
 ],
 [
  "Gemini 3.8 Flash",
  88.9,
  69.5,
  43.5,
  58.2,
  67.3
 ],
 [
  "Gemini 4 Carbon",
  94.5,
  68.5,
  42.2,
  59.3,
  61.4
 ],
 [
  "Qwen3-VL-4B",
  41.6,
  54.8,
  16.6,
  46.0,
  50.1
 ],
 [
  "InternVL3.5-4B",
  38.9,
  52.4,
  14.0,
  46.3,
  42.8
 ],
 [
  "Gemma-3-4B-IT",
  38.7,
  42.9,
  5.0,
  38.7,
  35.2
 ],
 [
  "DeepSeek-VL2-Tiny",
  36.4,
  40.2,
  0.0,
  37.6,
  32.6
 ],
 [
  "Qwen3-VL-8B",
  41.9,
  61.1,
  24.9,
  55.6,
  47.6
 ],
 [
  "InternVL3.5-8B",
  40.3,
  52.4,
  10.3,
  48.3,
  45.0
 ],
 [
  "LLaVA-OneVision-7B",
  38.9,
  48.9,
  6.3,
  43.2,
  33.5
 ],
 [
  "Gemma-3-12B-IT",
  40.2,
  42.0,
  9.0,
  28.5,
  39.2
 ],
 [
  "InternVL3.5-14B",
  40.4,
  49.3,
  8.3,
  45.2,
  46.1
 ],
 [
  "DeepSeek-VL2-Small",
  40.7,
  44.3,
  2.7,
  40.7,
  38.4
 ],
 [
  "Gemma-3-27B-IT",
  40.9,
  43.7,
  12.6,
  31.1,
  42.9
 ],
 [
  "Qwen3-VL-32B",
  46.2,
  60.1,
  25.6,
  52.3,
  49.8
 ]
];
const $ = id => document.getElementById(id);
const authors = ['Jia Li','Abdullah Khajamohideen','Ngoc Thien Dang Nguyen','Damien Delgado','Feiyu Du','Wenjie Zhao','Joel Gurivireddy','Jon E. Froehlich','Yuhang Zhao','Yapeng Tian'];
$('authors').innerHTML=authors.map((name,i)=>`<span>${name}<sup>${i===7?2:i===8?3:1}</sup></span>`).join(' ');
$('bib').textContent=`@unpublished{li2026situated,
  title = {Evaluating Situated Affordances in Egocentric Video},
  author = {${authors.join(' and\n            ')}},
  year = {2026},
  note = {Preprint}
}`;
$('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText($('bib').textContent);$('copy').textContent='Copied'}
  catch{window.getSelection().selectAllChildren($('bib'));$('copy').textContent='Selected for copying'}
  setTimeout(()=>$('copy').textContent='Copy BibTeX',2500)
};
const frames=[...document.querySelectorAll('.frames button')];
const reasons=[
 'The pot is still on the stove. It needs to move over the sink before the water can be drained safely.',
 'The pot is at the sink, but without a strainer underneath, the noodles could go down the drain.',
 'The strainer can catch the noodles. Pouring is possible, but the water has yet to drain.',
 'The water has drained through the strainer, leaving the noodles behind.'
];
let timer;
function select(i){
  frames.forEach((frame,j)=>frame.setAttribute('aria-pressed',i===j));
  $('possible').textContent=i===3?'—':i===2?'Yes':'No';
  $('outcome').textContent=i===3?'Yes':'No';
  $('why').textContent=reasons[i];
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='▶  Play sequence'}
frames.forEach((frame,i)=>frame.onclick=()=>{stop();select(i)});
$('play').onclick=()=>{
  if(timer)return stop();
  let i=0;select(i);$('play').textContent='Ⅱ  Pause';
  timer=setInterval(()=>{select(++i);if(i===3)stop()},2600)
};
const notes=['','Exact-set accuracy on 3,051 questions with images. The model must select every correct part and no extra parts.','Accuracy across 1,003 moments. Each question asks whether an action is possible or an outcome has occurred.','Both judgments must be correct on each of 301 pairs where the reference answer changes.','Both judgments must be correct on each of 354 pairs where the reference answer stays the same.','Accuracy across 1,003 moments when the model must choose the option with the correct judgment and supporting condition.'];
function render(){
 const k=Number($('metric').value);
 $('metric-note').textContent=notes[k];
 $('chart').innerHTML=[...scores].sort((a,b)=>b[k]-a[k]).map(row=>
  `<div class="row"><span>${row[0]}</span><div class="pool"><div style="width:${row[k]}%"></div></div><b>${row[k].toFixed(1)}%</b></div>`).join('');
}
$('metric').onchange=render;render();
