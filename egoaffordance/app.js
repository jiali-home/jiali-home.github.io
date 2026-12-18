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
const descriptions = ['Pot of noodles on the stove', 'Pot at the sink with no strainer underneath', 'Pot held above the strainer', 'Water drained through the strainer']
// These are cropped teaching views, distinct from the scored cutoffs below.
const pot = $('pot')
const times = [2, 5, 6, 11]
function closeDetail() {
  $('closer').hidden = true
  frames.forEach(button => button.setAttribute('aria-pressed', 'false'))
}
frames.forEach((button,i) => button.onclick = () => {
  if (button.getAttribute('aria-pressed') === 'true') return closeDetail()
  pot.pause()
  pot.currentTime = times[i]
  frames.forEach((item,j) => item.setAttribute('aria-pressed', i === j))
  $('moment').src = 'assets/frame-00' + (i+2) + '.jpg'
  $('moment').alt = descriptions[i]
  $('stage').textContent = times[i] + ' s · ' + button.dataset.name
  $('possible').textContent = ['No','No','Yes','Done'][i]
  $('outcome').textContent = i === 3 ? 'Yes' : 'No'
  $('closer').hidden = false
  $('why').textContent = reasons[i]
})
pot.addEventListener('play', closeDetail)
pot.addEventListener('seeking', () => {
  const i = frames.findIndex(button => button.getAttribute('aria-pressed') === 'true')
  if (i >= 0 && Math.abs(pot.currentTime - times[i]) > 0.05) closeDetail()
})
const goals=[...document.querySelectorAll('.choices button')]
const parts=['The <strong>interior</strong> (green) holds the tea bag.', 'The <strong>handle</strong> (blue) gives your fingers a loop to grip.', 'The <strong>body</strong> (red) gives your hand a broad surface to grasp.']
goals.forEach((button,i)=>button.onclick=()=>{
  goals.forEach((item,j)=>item.setAttribute('aria-pressed',i===j))
  $('part').innerHTML=parts[i]
})
const notes=['','Exact-set accuracy on 3,051 questions with images. The model must select every correct part and no extra parts.','Accuracy across 1,003 moments. Each question asks whether an action is possible or an outcome has occurred.','Both judgments must be correct on each of 301 pairs where the reference answer changes.','Both judgments must be correct on each of 354 pairs where the reference answer stays the same.','Accuracy across 1,003 moments when the model must choose the option with the correct judgment and supporting condition.'];
function render(){
 const k=Number($('metric').value);
 $('metric-note').textContent=notes[k];
 $('chart').innerHTML=[...scores].sort((a,b)=>b[k]-a[k]).map(row=>
  `<div class="score"><span>${row[0]}</span><div class="pool"><div style="width:${row[k]}%"></div></div><b>${row[k].toFixed(1)}%</b></div>`).join('');
}
$('metric').onchange=render;render();
const links = [...document.querySelectorAll('.toc a')]
function trackSection() {
  const atEnd = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2
  const active = atEnd ? links.at(-1) : links.filter(a => document.querySelector(a.hash).getBoundingClientRect().top <= 100).pop() || links[0]
  for (const link of links) {
    if (link === active) link.setAttribute('aria-current', 'location')
    else link.removeAttribute('aria-current')
  }
}
window.addEventListener('scroll', trackSection, {passive:true})
window.addEventListener('resize', trackSection)
trackSection()


const options = [...document.querySelectorAll('#decision button')]
const counts = [3, 0, 7, 5]
const feedback = [
  'Exactly. The transfer is complete. Only 3 of 15 models chose this answer.',
  'The noodles are visible in the strainer. That gives us enough evidence to answer. No model chose this option.',
  'The “No” fits, but the reason belongs to an earlier moment. Seven models chose this option.',
  'That was true at 6.5 seconds. By 11 seconds the noodles are already in the strainer. Five models chose this option.'
]
options.forEach((button, i) => {
  button.onclick = () => {
    options.forEach((item, j) => {
      item.setAttribute('aria-pressed', i === j)
      item.dataset.reference = String(j === 0)
      if (!item.querySelector('small')) {
        const label = document.createElement('small')
        label.textContent = (j === 0 ? 'Reference answer · ' : '') + counts[j] + ' of 15 models'
        item.append(label)
      }
    })
    $('feedback').textContent = feedback[i]
  }
})
