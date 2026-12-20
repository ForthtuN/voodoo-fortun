import { icons } from './controls'
import { t } from './i18n'

const selector = '.select-wrap > select.select-native, .picker .choice > select.choice-list'
type Control = {
  select: HTMLSelectElement
  trigger: HTMLButtonElement
  value: HTMLElement
}
type Menu = Control & {
  list: HTMLElement
  rows: HTMLElement[]
  active: number
  prefix: string
  selected: number
  lastKey: number
  events: AbortController
}

const controls = new WeakMap<Element, Control>()
let current: Menu | undefined
let serial = 0

export function optionAvailable(option: HTMLOptionElement): boolean {
  return !option.disabled && !option.hidden && !option.closest('optgroup[disabled], optgroup[hidden]')
}

function openPopover(trigger: HTMLElement): Element | null {
  try {
    return trigger.closest('[popover]:popover-open')
  } catch {
    // Older WebKit rejects the pseudo-class even when no popover exists.
    return null
  }
}

function labelValue(value: HTMLElement, option: HTMLOptionElement | undefined, fallback = ''): void {
  const text = option?.label ?? fallback
  value.dir = option?.dir || (/^\d+\s*[×x]\s*\d+$/.test(text) ? 'ltr' : 'auto')
  if (value.textContent !== text) value.textContent = text
}

function enhance(select: HTMLSelectElement): Control {
  const trigger = document.createElement('button')
  trigger.type = 'button'
  trigger.id = select.id ? select.id + '-trigger' : 'dropdown-trigger-' + ++serial
  trigger.className = 'dropdown-trigger'
  trigger.setAttribute('role', 'combobox')
  trigger.setAttribute('aria-haspopup', 'listbox')
  trigger.setAttribute('aria-expanded', 'false')
  const labels = [...select.labels]
  const labelledBy = select.getAttribute('aria-labelledby')
  if (labelledBy) trigger.setAttribute('aria-labelledby', labelledBy)
  else trigger.setAttribute('aria-label', select.getAttribute('aria-label') || labels.map(l => l.textContent).join(' ').trim())
  const value = document.createElement('bdi')
  trigger.innerHTML = icons.chevron
  trigger.prepend(value)
  const control = { select, trigger, value }
  controls.set(select, control)
  controls.set(trigger, control)
  trigger.addEventListener('click', () => {
    if (current?.trigger === trigger) closeDropdown()
    else openDropdown(control)
  })
  // The settings stepper already draws its abbreviated caption and pips.
  const choice = select.closest('.picker .choice')
  if (choice) {
    choice.querySelector(':scope > span:last-of-type')?.setAttribute('aria-hidden', 'true')
    choice.append(trigger)
  } else select.after(trigger)
  for (const label of labels) label.htmlFor = trigger.id
  select.tabIndex = -1
  select.setAttribute('aria-hidden', 'true')
  select.hidden = true
  return control
}

export function dropdownTarget(element: HTMLElement | null): HTMLElement | null {
  return element && (controls.get(element)?.trigger ?? element)
}

function syncStepper(picker: HTMLElement, select: HTMLSelectElement, text: string, disabled: boolean): void {
  const index = select.selectedIndex
  const custom = index < 0
  const caption = picker.querySelector<HTMLElement>('.choice > span:last-of-type')!
  const short = picker.closest<HTMLElement>('.setting-row')?.dataset.rowKey === 'upscaler_mode' ? text.split(' · ')[0] : text
  if (caption.textContent !== short) caption.textContent = short
  const count = select.length + Number(custom)
  const pips = picker.querySelector<HTMLElement>('.pips')!
  const visible = count > 12 ? 0 : count
  if (pips.childElementCount !== visible) {
    pips.classList.toggle('many', count > 7)
    pips.replaceChildren(...Array.from({ length: visible }, () => document.createElement('i')))
  }
  const selected = custom ? count - 1 : index
  for (const [i, pip] of [...pips.children].entries()) pip.classList.toggle('on', i === selected)
  const [previous, next] = picker.querySelectorAll<HTMLButtonElement>('.step')
  previous.disabled = disabled || (!custom && ![...select.options].slice(0, index).some(optionAvailable))
  next.disabled = disabled || (!custom && ![...select.options].slice(index + 1).some(optionAvailable))
  picker.classList.toggle('locked', disabled)
}

function sync(control: Control): void {
  const { select, trigger, value } = control
  const disabled = select.matches(':disabled') || ![...select.options].some(optionAvailable)
  if (trigger.disabled !== disabled) trigger.disabled = disabled
  const picker = trigger.closest<HTMLElement>('.picker')
  labelValue(value, select.selectedOptions[0], picker ? t('Custom') : '')
  if (picker) syncStepper(picker, select, value.textContent ?? '', disabled)
  if (current?.select === select && (disabled || current.selected !== select.selectedIndex)) closeDropdown()
}

// A property assignment to value or selectedIndex produces no DOM mutation.
export function syncDropdowns(root: ParentNode): void {
  if (root instanceof HTMLSelectElement) {
    if (root.matches(selector)) sync(controls.get(root) ?? enhance(root))
    return
  }
  for (const select of root.querySelectorAll<HTMLSelectElement>(selector)) sync(controls.get(select) ?? enhance(select))
}

export function closeDropdown(root?: ParentNode): void {
  if (!current || (root && !root.contains(current.trigger))) return
  const { trigger, list, events } = current
  current = undefined
  events.abort()
  list.remove()
  trigger.setAttribute('aria-expanded', 'false')
  trigger.removeAttribute('aria-controls')
  trigger.removeAttribute('aria-activedescendant')
}

function placement(rect: DOMRect, width: number, height: number, viewportWidth: number, viewportHeight: number, rtl: boolean, zoom: number) {
  const gutter = 8
  const gap = 5
  const above = rect.top / zoom - gap - gutter
  const below = (viewportHeight - rect.bottom) / zoom - gap - gutter
  const up = height > below && above > below
  const left = rtl ? rect.right / zoom - width : rect.left / zoom
  return {
    up,
    left: Math.max(gutter, Math.min(left, viewportWidth / zoom - width - gutter)),
    top: up ? Math.max(gutter, rect.top / zoom - gap - height) : rect.bottom / zoom + gap,
    maxHeight: Math.max(0, Math.min(height, up ? above : below)),
  }
}

function position({ trigger, list }: Menu): void {
  const anchor = trigger.closest('.picker') ?? trigger
  const rect = anchor.getBoundingClientRect()
  // Only the browser preview fallback uses CSS zoom. Native zoom already
  // changes viewport units and must not be applied a second time.
  const zoom = Number(document.documentElement.style.zoom) || 1
  const maxWidth = Math.max(0, window.innerWidth / zoom - 16)
  list.style.maxWidth = maxWidth + 'px'
  list.style.minWidth = Math.min(rect.width / zoom, maxWidth) + 'px'
  const { up, top, left, maxHeight } = placement(rect, list.offsetWidth, list.offsetHeight,
    window.innerWidth, window.innerHeight, getComputedStyle(trigger).direction === 'rtl', zoom)
  list.classList.toggle('opens-up', up)
  list.style.maxHeight = maxHeight + 'px'
  list.style.left = left + 'px'
  list.style.top = top + 'px'
}

function activate(menu: Menu, index: number): void {
  const { list, trigger, rows } = menu
  const row = rows[index]
  rows[menu.active]?.classList.remove('active')
  menu.active = index
  row.classList.add('active')
  trigger.setAttribute('aria-activedescendant', row.id)
  // scrollIntoView can scroll the launching pane and dismiss its own menu.
  const bottom = row.offsetTop + row.offsetHeight + 5
  if (row.offsetTop < list.scrollTop + 5) list.scrollTop = row.offsetTop - 5
  else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight
}

function choose(menu: Menu, index: number): void {
  const { select, trigger } = menu
  const option = select.options[index]
  if (!option || !optionAvailable(option) || select.matches(':disabled')) return
  closeDropdown()
  trigger.focus({ preventScroll: true })
  if (index === select.selectedIndex) return
  select.selectedIndex = index
  sync(menu)
  select.dispatchEvent(new Event('change', { bubbles: true }))
  if (select.isConnected) sync(menu)
}

function openDropdown(control: Control): void {
  const { trigger, select } = control
  if (!trigger.isConnected || trigger.closest('[hidden], [inert]') ||
      select.matches(':disabled') || !trigger.getClientRects().length) return
  const options = [...select.options]
  const enabled = options.filter(optionAvailable)
  if (!enabled.length) return
  const selected = select.selectedIndex
  const nearest = enabled.reduce((best, option) =>
    Math.abs(option.index - selected) < Math.abs(best.index - selected) ? option : best)
  closeDropdown()
  trigger.focus({ preventScroll: true })
  const list = document.createElement('div')
  list.className = 'dropdown-list'
  list.id = 'dropdown-list'
  list.setAttribute('role', 'listbox')
  for (const key of ['aria-label', 'aria-labelledby']) {
    const name = trigger.getAttribute(key)
    if (name) list.setAttribute(key, name)
  }
  const menu: Menu = {
    ...control, list, rows: [], active: -1, selected, prefix: '', lastKey: 0, events: new AbortController(),
  }
  // Index by native option position, including gaps for hidden groups.
  function appendOption(parent: HTMLElement, option: HTMLOptionElement): void {
    if (option.hidden) return
    const index = option.index
    const row = document.createElement('div')
    row.id = 'dropdown-option-' + index
    row.dataset.index = String(index)
    row.setAttribute('role', 'option')
    row.setAttribute('aria-selected', String(option.selected))
    row.setAttribute('aria-disabled', String(!optionAvailable(option)))
    if (option.title) row.title = option.title
    const label = document.createElement('bdi')
    labelValue(label, option)
    if (option.selected) row.innerHTML = icons.check
    row.prepend(label)
    menu.rows[index] = row
    parent.append(row)
  }
  for (const child of select.children) {
    if (child instanceof HTMLOptionElement) appendOption(list, child)
    else if (child instanceof HTMLOptGroupElement && !child.hidden) {
      const group = document.createElement('div')
      group.className = 'dropdown-group'
      group.setAttribute('role', 'group')
      const header = document.createElement('div')
      header.className = 'dropdown-group-label'
      header.id = 'dropdown-group-' + list.childElementCount
      header.setAttribute('role', 'presentation')
      header.textContent = child.label
      group.setAttribute('aria-labelledby', header.id)
      if (child.disabled) group.setAttribute('aria-disabled', 'true')
      group.append(header)
      for (const option of child.children) {
        if (option instanceof HTMLOptionElement) appendOption(group, option)
      }
      list.append(group)
    }
  }
  const owner = openPopover(trigger) ?? trigger.closest('dialog[open]') ?? document.body
  list.popover = 'manual'
  owner.append(list)
  list.showPopover?.()
  current = menu
  trigger.setAttribute('aria-expanded', 'true')
  trigger.setAttribute('aria-controls', list.id)
  position(menu)
  activate(menu, nearest.index)

  const { signal } = menu.events
  const dismiss = () => closeDropdown()
  list.addEventListener('mousedown', event => event.preventDefault())
  list.addEventListener('click', event => {
    // The profile menu lives outside its fieldset. Its click must not
    // dismiss the editor opened by the select's change handler.
    event.stopPropagation()
    const row = (event.target as Element).closest<HTMLElement>('[role=option]')
    if (row) choose(menu, Number(row.dataset.index))
  })
  document.addEventListener('pointerdown', event => {
    if (!trigger.contains(event.target as Node) && !list.contains(event.target as Node)) dismiss()
  }, { capture: true, signal })
  window.addEventListener('scroll', event => {
    if (event.target === document || event.target === window ||
        (event.target instanceof Element && event.target.contains(trigger))) dismiss()
  }, { capture: true, signal })
  window.addEventListener('resize', dismiss, { signal })
  window.addEventListener('blur', dismiss, { signal })
  trigger.addEventListener('blur', dismiss, { signal })
  owner.addEventListener('beforetoggle', event => {
    if ((event as ToggleEvent).newState === 'closed') dismiss()
  }, { signal })
  owner.addEventListener('close', dismiss, { signal })
}

function navigateMenu(menu: Menu, key: string, now: number): void {
  const options = [...menu.select.options].filter(optionAvailable)
  const at = options.findIndex(option => option.index === menu.active)
  let next: HTMLOptionElement | undefined
  if (key.length > 1) menu.prefix = ''
  if (key === 'Home') next = options[0]
  else if (key === 'End') next = options.at(-1)
  else if (key === 'ArrowUp') next = options[at - 1]
  else if (key === 'ArrowDown') next = options[at + 1]
  else {
    const letter = key.toLocaleLowerCase(document.documentElement.lang || undefined)
    if (now - menu.lastKey > 600 || menu.prefix === letter) menu.prefix = ''
    const start = menu.prefix ? at : at + 1
    menu.prefix += letter
    menu.lastKey = now
    next = [...options.slice(start), ...options.slice(0, start)].find(option =>
      option.label.trimStart().toLocaleLowerCase(document.documentElement.lang || undefined).startsWith(menu.prefix))
  }
  if (next) activate(menu, next.index)
}

function handleKey(event: KeyboardEvent): void {
  const control = controls.get(event.target as Element)
  if (!control || event.target !== control.trigger || event.isComposing) return
  const { key } = event
  if (key === 'Tab') {
    closeDropdown()
    return
  }
  const altDown = !current && event.altKey && key === 'ArrowDown'
  if (event.ctrlKey || event.metaKey || (event.altKey && !altDown)) return
  const confirm = key === 'Enter' || key === ' '
  // Closed Settings pickers leave row navigation, reset and tab shortcuts alone.
  if (!current && !confirm && !altDown && control.trigger.closest('#settings-content .setting-row')) return
  const vertical = key === 'ArrowUp' || key === 'ArrowDown'
  if (!confirm && !vertical && key !== 'Home' && key !== 'End' && key.length !== 1 &&
      !(current && ['Escape', 'ArrowLeft', 'ArrowRight'].includes(key))) return
  event.preventDefault()
  event.stopImmediatePropagation()
  if (confirm && event.repeat) return
  if (key === 'Escape') {
    closeDropdown()
    control.trigger.focus({ preventScroll: true })
    return
  }
  if (current && confirm) {
    choose(current, current.active)
    return
  }
  if (!current) {
    openDropdown(control)
    if (vertical || confirm) return
  }
  if (current && key !== 'ArrowLeft' && key !== 'ArrowRight') navigateMenu(current, key, event.timeStamp)
}

export function installDropdowns(root: HTMLElement, capturing: () => boolean): void {
  syncDropdowns(root)
  document.addEventListener('keydown', event => {
    if (!capturing()) handleKey(event)
  }, true)
  root.addEventListener('change', event => {
    const control = controls.get(event.target as Element)
    if (control) sync(control)
  }, true)
  const observer = new MutationObserver(records => {
    if (current && (!current.trigger.isConnected ||
        current.trigger.closest('[hidden], [inert], dialog:not([open]), details:not([open])'))) closeDropdown()
    const changed = new Set<HTMLSelectElement>()
    for (const record of records) {
      const target = record.target instanceof Element ? record.target : record.target.parentElement
      const select = target?.closest('select')
      if (select) {
        if (current?.select === select && (target !== select || record.type === 'childList')) closeDropdown()
        changed.add(select)
      } else if (target instanceof HTMLFieldSetElement && record.attributeName === 'disabled') {
        syncDropdowns(target)
      } else {
        for (const node of record.addedNodes) {
          if (!(node instanceof HTMLElement) || !node.isConnected) continue
          if (node instanceof HTMLSelectElement) changed.add(node)
          else if (node.childElementCount && node.querySelector('select')) syncDropdowns(node)
        }
      }
    }
    for (const select of changed) if (select.isConnected) syncDropdowns(select)
  })
  observer.observe(root, {
    subtree: true, childList: true, characterData: true,
    attributeFilter: ['disabled', 'hidden', 'inert', 'open', 'selected', 'label'],
  })
}
