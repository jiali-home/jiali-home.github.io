const waves = {"siren": [2256, 2181, 2249, 2318, 2050, 2151, 1688, 2493, 2424, 1837, 2230, 2039, 1738, 2192, 2254, 2136, 2472, 2464, 1987, 1927, 2229, 2065, 2477, 2300, 2085, 2037, 1830, 2250, 1902, 2056, 1897, 2092, 2142, 2214, 1980, 1998, 1901, 1720, 1557, 1840, 1606, 1686, 1840, 1615, 1729, 1637, 1814, 1912, 1685, 1980, 1615, 1559, 1548, 1607, 1342, 1569, 1460, 1396, 1808, 1458, 1549, 1240, 1323, 1079, 1201, 933, 959, 1151, 1026, 1167, 1224, 835, 1, 0, 0, 0, 0, 0, 0, 0], "silence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "noise": [831, 902, 920, 921, 847, 894, 917, 878, 929, 885, 894, 887, 861, 877, 900, 890, 870, 901, 875, 934, 854, 876, 855, 870, 848, 906, 947, 882, 842, 876, 894, 914, 911, 912, 939, 845, 904, 924, 918, 898, 889, 906, 883, 918, 937, 919, 907, 867, 872, 905, 887, 904, 923, 887, 905, 899, 900, 907, 918, 908, 893, 882, 871, 929, 914, 886, 902, 889, 893, 930, 925, 855, 377, 0, 0, 0, 0, 0, 0, 0], "music": [890, 1196, 2013, 2064, 2250, 1856, 1604, 1957, 1848, 1169, 932, 2187, 2248, 2166, 1097, 2063, 2573, 2715, 3019, 1590, 1185, 974, 796, 564, 501, 517, 490, 427, 545, 877, 1149, 1279, 1122, 1764, 2696, 3067, 2527, 1062, 2427, 2686, 2695, 2526, 2068, 1017, 298, 83, 978, 2019, 2511, 2582, 2384, 1890, 1271, 706, 370, 446, 1879, 2444, 2556, 2406, 1334, 2208, 2241, 2298, 1997, 2021, 2737, 2641, 2603, 1908, 1845, 1988, 28, 0, 0, 0, 0, 0, 0, 0], "voices": [586, 726, 822, 1313, 917, 853, 2103, 5756, 3575, 1591, 2016, 3786, 4189, 4876, 6420, 7794, 4103, 1998, 1947, 4024, 5125, 4699, 2187, 830, 3144, 4295, 3374, 1319, 725, 364, 149, 119, 649, 797, 429, 170, 98, 847, 1421, 2031, 2544, 1858, 1868, 1332, 1122, 1803, 1771, 1812, 1423, 1266, 777, 2081, 2272, 1417, 1860, 2267, 1381, 624, 281, 287, 302, 246, 94, 121, 3880, 2417, 1184, 1145, 2427, 3424, 2262, 1442, 851, 1883, 489, 660, 1251, 851, 1144, 1066], "animals": [548, 1363, 636, 1280, 997, 615, 451, 644, 676, 813, 530, 434, 647, 1117, 1125, 1023, 720, 596, 554, 515, 719, 414, 294, 270, 246, 237, 232, 275, 284, 723, 3215, 1714, 1315, 1023, 1050, 502, 363, 292, 255, 398, 1031, 364, 380, 538, 301, 330, 324, 357, 1139, 1648, 1821, 1711, 2019, 1581, 1884, 1863, 2349, 1638, 1979, 1941, 1719, 1094, 799, 743, 958, 712, 279, 254, 2067, 3153, 1052, 494, 327, 274, 154, 258, 200, 204, 488, 164], "static": [1072, 1204, 1191, 1262, 1144, 1174, 1203, 1220, 1280, 1139, 1235, 1210, 1173, 1166, 1226, 1176, 1231, 1225, 1253, 1247, 1227, 1203, 1215, 1255, 1199, 1167, 1240, 1212, 1210, 1131, 1195, 1253, 1176, 1172, 1298, 1254, 1212, 1161, 1194, 1213, 1180, 1194, 1279, 1204, 1193, 1227, 1185, 1239, 1264, 1246, 1230, 1272, 1267, 1184, 1223, 1282, 1256, 1238, 1277, 1264, 1174, 1198, 1195, 1190, 1226, 1232, 1214, 1197, 1248, 1243, 1172, 1164, 1295, 1227, 1171, 1171, 1177, 1241, 1231, 498], "quiet": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "fork": [1457, 1758, 731, 624, 581, 553, 584, 655, 678, 559, 578, 831, 835, 713, 656, 464, 427, 444, 480, 618, 1433, 593, 492, 449, 518, 758, 638, 599, 661, 484, 483, 529, 713, 6127, 2047, 543, 635, 514, 590, 426, 593, 534, 582, 1204, 2121, 690, 582, 518, 386, 458, 468, 594, 621, 473, 526, 469, 1027, 3161, 4526, 4388, 910, 539, 542, 459, 535, 423, 1708, 575, 657, 531, 541, 698, 918, 939, 767, 673, 628, 492, 567, 368], "rooster": [320, 335, 333, 324, 302, 323, 335, 336, 481, 999, 1611, 1457, 1080, 1789, 2023, 1810, 1821, 1941, 1881, 1805, 1879, 1857, 1705, 1931, 1598, 1568, 1882, 2083, 2285, 2412, 2397, 2419, 2335, 2363, 2408, 2751, 3115, 3112, 3018, 2973, 2932, 2972, 2946, 2799, 2605, 1217, 177, 122, 303, 187, 159, 203, 204, 230, 239, 242, 253, 265, 284, 296, 264, 264, 281, 290, 284, 321, 306, 288, 288, 296, 287, 287, 305, 361, 377, 348, 446, 514, 501, 216]};
const $ = selector => document.querySelector(selector);
const video = $('video'), play = $('#play'), seek = $('input'), mute = $('#mute');
const clips = document.querySelectorAll('[data-clip]');
const descriptions = {
  siren:$('#observation').textContent,
  voices:'With the original audio, both models highlight the woman and parts of the baby. Try switching to the animal sounds.',
  quiet:'The clip is silent. The previous model still marks parts of the people in red.',
  static:'With only noise on the soundtrack, the previous model still highlights parts of the woman and baby.',
  animals:'The bird, lion and dog are all off screen. The previous model still highlights the woman. Our model leaves the mask empty.',
  fork:'A tuning fork is audible. TPAVI marks parts of the people even though the tuning fork is out of view.',
  rooster:'You hear a rooster crowing. TPAVI highlights the musicians, even though neither of them is making that sound.',
  music:'The music comes from off screen. The previous model still marks the ambulance. Our model leaves the mask empty.',
  noise:'Only noise is audible. The previous model still highlights the ambulance. Our model leaves the mask empty.',
  silence:'The soundtrack is silent. The previous model still highlights the ambulance. Our model leaves the mask empty.'
};
function start(){
  video.play().catch(error => {
    if(error.name !== 'AbortError') video.controls = true;
  });
}
const scenes = {
  street:['siren','silence','noise','music'],
  family:['voices','quiet','static','animals','fork'],
  duet:['rooster']
};
const sceneButtons = document.querySelectorAll('[data-scene]');
let scene = sceneButtons[0];
for(const choice of sceneButtons){
  choice.onclick = () => {
    scene = choice;
    const keys = scenes[choice.dataset.scene];
    for(const item of sceneButtons) item.setAttribute('aria-pressed',item===choice);
    for(const item of clips) item.hidden = !keys.includes(item.dataset.clip) || keys.length===1;
    $('#demo .tracks').hidden = keys.length===1;
    $('#fixed-track').hidden = keys.length!==1;
    $('#demo .tracks').classList.toggle('five',keys.length===5);
    selectClip(document.querySelector('[data-clip="'+keys[0]+'"]'));
  };
}
function selectClip(button){
  const key = button.dataset.clip;
  const running = !video.paused;
  for(const b of clips) b.setAttribute('aria-pressed', b===button);
  const named = key==='fork'||key==='rooster';
  const labels = document.querySelectorAll('#demo .labels span');
  labels[0].textContent = named ? 'TPAVI' : 'Previous model';
  labels[1].textContent = named ? 'TPAVI + ours' : 'Ours';
  video.poster = 'assets/'+key+'.jpg';
  video.src = 'assets/'+key+'.mp4';
  video.setAttribute('aria-label',scene.textContent+' with '+button.textContent+'. '+labels[0].textContent+' on the left, '+labels[1].textContent+' on the right.');
  $('#observation').textContent = descriptions[key];
  update();
  if(running) start();
}
for(const button of clips){
  const key = button.dataset.clip;
  const samples = waves[key], peak = Math.max(1,...samples);
  const bars = samples.filter((_,i)=>i%2===0).map((v,i)=>{
    const h = Math.max(.25,14*v/peak);
    return 'M'+(2+4*i)+' '+(16-h)+'v'+2*h;
  });
  button.insertAdjacentHTML('beforeend','<svg aria-hidden="true" viewBox="0 0 160 32"><path d="'+bars.join('')+'"/></svg>');
  button.onclick = () => selectClip(button);
}
function update(){
  seek.value = video.currentTime;
  $('output').textContent = '0:0'+Math.floor(video.currentTime)+' / 0:05';
  play.textContent = video.paused ? '▶ Play' : 'Ⅱ Pause';
  mute.textContent = video.muted ? 'Unmute' : 'Mute';
}
video.controls = false;
$('.controls').hidden = false;
for(const event of ['play','pause','timeupdate','volumechange','ended']) video.addEventListener(event,update);
play.onclick = video.onclick = () => video.paused ? start() : video.pause();
seek.oninput = () => video.currentTime = Number(seek.value);
mute.onclick = () => video.muted = !video.muted;
$('#copy').onclick = async function(){
  try {
    await navigator.clipboard.writeText($('pre').textContent);
    this.textContent = 'Copied';
  } catch {
    getSelection().selectAllChildren($('pre'));
    this.textContent = 'Selected for copying';
  }
  setTimeout(()=>this.textContent='Copy BibTeX',2500);
};

const examples = document.querySelectorAll('[data-example]');
const masks = document.querySelectorAll('.gallery img:not(:first-of-type)');
const silentCaption = $('#gallery-note').textContent;
for(const button of examples){
  button.onclick = () => {
    for(const item of examples) item.setAttribute('aria-pressed',item===button);
    const track = button.dataset.example;
    const matched = track==='siren';
    masks.forEach((image,i)=>{
      image.src='assets/'+track+(i+1)+'.webp';
      image.alt=(matched || i===1 || i===2) ? 'White regions on each of the four objects' : 'Four empty masks';
    });
    $('#gallery-note').textContent = matched ?
      'With the original audio, both models mark the sound sources in white. Compare their shapes with the ground truth.' :
      track==='silence' ? silentCaption :
      'With '+(track==='music'?'off-screen sounds':'noise')+', the correct masks are empty. SAMA and CAVP still highlight objects in white.';
  };
}
const links = [...document.querySelectorAll('.toc a')];
const sections = links.map(a=>$(a.hash));
function showSection(){
  let current = 0;
  sections.forEach((section,i)=>{
    if(section.getBoundingClientRect().top <= innerHeight*.28) current=i;
  });
  if(scrollY+innerHeight >= document.documentElement.scrollHeight-2) current=links.length-1;
  links.forEach((link,i)=>{
    if(i===current) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  });
}
addEventListener('scroll',showSection,{passive:true});
addEventListener('resize',showSection);
showSection();
