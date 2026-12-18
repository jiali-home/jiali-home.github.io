const video = document.querySelector('#demo video')
const copy = document.querySelector('#copy')
let scene = 'read'
let timer

function toggle(group, action) {
  const buttons = document.querySelectorAll('[data-' + group + ']')
  for (const button of buttons) button.onclick = () => {
    if (button.getAttribute('aria-pressed') === 'true') return
    for (const item of buttons) item.setAttribute('aria-pressed', String(item === button))
    action(button.dataset[group])
  }
}

toggle('scene', value => {
  scene = value
  const name = scene === 'read' ? 'Reading' : 'Organizing'
  video.setAttribute('aria-label', name + ' comparison, GLC left, ARGaze right')
  const playing = !video.paused
  for (const item of document.querySelectorAll('[data-caption]')) item.hidden = item.dataset.caption !== scene
  video.poster = 'assets/' + scene + '.jpg'
  video.src = 'assets/' + scene + '.mp4'
  if (playing) video.play().catch(() => {})
})

copy.onclick = async () => {
  const code = document.querySelector('code')
  clearTimeout(timer)
  try {
    await navigator.clipboard.writeText(code.textContent)
    copy.textContent = 'Copied'
  } catch {
    window.getSelection().selectAllChildren(code)
    copy.textContent = 'Selected for copying'
  }
  timer = setTimeout(() => { copy.textContent = "Copy BibTeX" }, 2400)
}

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

// Show the same frames as the GIF with native text and precise playback controls.
function setupWalkthrough(steps) {
  const figure = document.querySelector('#forward')
  const stage = figure.querySelector('#stage')
  const slider = figure.querySelector('#step')
  const play = figure.querySelector('#play')
  const prev = figure.querySelector('#prev')
  const next = figure.querySelector('#next')
  let index = 0
  let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches
  let visible = false
  let timeout

  function schedule() {
    clearTimeout(timeout)
    if (playing && visible && !document.hidden) {
      timeout = setTimeout(() => render((index + 1) % steps.length), index === steps.length - 1 ? 5100 : 3400)
    }
  }
  function render(n) {
    index = n
    const [title, description] = steps[n]
    const url = 'assets/forward/' + (n + 1) + '.webp'
    stage.src = url
    stage.alt = title + '. Select to enlarge.'
    figure.querySelector('#stage-link').href = url
    slider.value = n + 1
    slider.setAttribute('aria-valuetext', (n + 1) + ' of ' + steps.length + ', ' + title)
    figure.querySelector('#stage-title').textContent = (n + 1) + ' / ' + steps.length + '   ' + title
    figure.querySelector('#stage-text').textContent = description
    prev.disabled = n === 0
    next.disabled = n === steps.length - 1
    play.textContent = playing ? 'Pause' : next.disabled ? 'Replay' : 'Play'
    schedule()
  }
  function select(n) {
    playing = false
    render(n)
  }
  prev.onclick = () => select(index - 1)
  next.onclick = () => select(index + 1)
  slider.oninput = () => select(Number(slider.value) - 1)
  play.onclick = () => {
    playing = !playing
    render(playing && next.disabled ? 0 : index)
  }
  render(0)
  figure.querySelector('#walkthrough').hidden = false
  new IntersectionObserver(([entry]) => {
    visible = entry.intersectionRatio >= 0.5
    schedule()
  }, { threshold: 0.5 }).observe(figure)
  document.addEventListener('visibilitychange', schedule)
}
if (typeof forwardSteps !== 'undefined') setupWalkthrough(forwardSteps)

const opening = document.querySelector('#opening')
const motion = document.querySelector('#motion')
let playOpening = !matchMedia('(prefers-reduced-motion: reduce)').matches
let inView = false
function syncOpening() {
  if (playOpening && inView && !document.hidden) {
    opening.play().catch(() => { motion.textContent = 'Play' })
  } else {
    opening.pause()
  }
}
motion.hidden = false
opening.controls = false
opening.onplay = () => { motion.textContent = 'Pause' }
opening.onpause = () => { motion.textContent = 'Play' }
motion.onclick = () => {
  playOpening = opening.paused
  if (playOpening) opening.play().catch(() => { opening.controls = true })
  else opening.pause()
}
new IntersectionObserver(([entry]) => {
  inView = entry.intersectionRatio >= 0.35
  syncOpening()
}, {threshold: 0.35}).observe(opening)
document.addEventListener('visibilitychange', syncOpening)
