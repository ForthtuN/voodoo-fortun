import assert from 'node:assert/strict'
import test from 'node:test'
import { Script } from 'node:vm'
import ts from 'typescript'
import { launcherScript, modules } from './launcher-source.mjs'

const source = modules.find(file => file.fileName === 'dropdown.ts')
const script = new Script(launcherScript(source.statements.filter(node => !ts.isImportDeclaration(node))
  .map(node => node.getText().replace(/^export /, '')).join('\n')))

// Supply the DOM surface used by the controller. Keep the actual opening,
// navigation, event dispatch, mutation callback and dismissal code together.
function fixture(owner = 'body') {
  const changes = []
  class Element extends EventTarget {
    children = []
    dataset = {}
    style = {}
    attributes = new Map()
    classList = { add(key) { this[key] = true }, remove(key) { this[key] = false }, toggle(key, value) { this[key] = value } }
    isConnected = true
    offsetWidth = 160
    offsetHeight = 180
    getBoundingClientRect() { return { left: 50, right: 210, top: 50, bottom: 86, width: 160 } }
    getClientRects() { return [this.getBoundingClientRect()] }
    setAttribute(name, value) { this.attributes.set(name, value) }
    removeAttribute(name) { this.attributes.delete(name) }
    getAttribute(name) { return this.attributes.get(name) }
    closest(selector) {
      if (selector.includes('dialog[open]') && owner === 'dialog') return portal
      if (selector.includes('[popover]:popover-open') && owner === 'popover') return portal
      if (selector === '[role=option]' && this.getAttribute('role') === 'option') return this
      return null
    }
    get childElementCount() { return this.children.length }
    replaceChildren(...children) { this.children = children }
    append(child) { this.children.push(child); child.parentElement = this }
    prepend(child) { this.children.unshift(child) }
    remove() { this.parentElement.children = this.parentElement.children.filter(child => child !== this) }
    focus() { document.activeElement = this }
    showPopover() { this.shown = true }
    contains(child) { return this === child || this.children.includes(child) }
  }
  class OptGroup extends Element {}
  class Option extends Element {
    closest(selector) {
      const group = this.parentElement
      if (group instanceof OptGroup && ((group.disabled && selector.includes('optgroup[disabled]')) ||
        (group.hidden && selector.includes('optgroup[hidden]')))) return group
      return super.closest(selector)
    }
  }
  class Select extends Element {
    id = 'field'
    labels = [{ textContent: 'Quality' }]
    selectedIndex = 0
    options = ['Auto', 'Absent', 'Alpha', 'Alpine', '3440×1440', 'New'].map((label, index) => Object.assign(new Option(), {
      label, index, value: index === 5 ? '' : index < 3 ? 'same' : String(index),
      disabled: index === 1,
    }))
    children = this.options
    get length() { return this.options.length }
    get selectedOptions() { return this.options.slice(this.selectedIndex, this.selectedIndex + 1) }
    matches(selector) { return selector === ':disabled' ? this.disabled : selector.includes('select.select-native') }
    closest(selector) { return selector === 'select' ? this : null }
    after(trigger) { root.append(trigger) }
    dispatchEvent(event) {
      this.onchange?.(event)
      if (event.bubbles) changes.push([event.type, this.selectedIndex, this.options[this.selectedIndex].value])
      return true
    }
  }
  const root = new Element(), portal = new Element(), select = new Select()
  const document = Object.assign(new Element(), {
    body: new Element(), documentElement: { style: {}, dir: 'rtl', lang: 'en' },
    createElement: tag => Object.assign(new Element(), { tag }),
  })
  root.querySelectorAll = selector => {
    assert.match(selector, /\.select-wrap > select\.select-native/)
    assert.match(selector, /\.picker \.choice > select\.choice-list/)
    return [select]
  }
  const app = {
    document, window: Object.assign(new Element(), { innerWidth: 800, innerHeight: 600 }),
    Element, HTMLElement: Element, HTMLSelectElement: Select, HTMLFieldSetElement: class {},
    HTMLOptionElement: Option, HTMLOptGroupElement: OptGroup,
    icons: { chevron: '', check: '' }, getComputedStyle: () => ({ direction: 'rtl' }),
    MutationObserver: class { constructor(callback) { app.mutate = callback } observe() {} },
    AbortController, Event, t: String,
  }
  script.runInNewContext(app)
  app.installDropdowns(root, () => false)
  const trigger = app.dropdownTarget(select)
  const menu = () => (owner === 'body' ? document.body : portal).children[0]
  function key(key, timeStamp = 100, extra = {}) {
    let handled = false
    app.handleKey({ key, target: trigger, timeStamp, preventDefault() { handled = true }, stopImmediatePropagation() {}, ...extra })
    return handled
  }
  const active = () => trigger.getAttribute('aria-activedescendant')
  return { app, root, select, trigger, menu, key, active, changes, document, portal }
}

test('placement flips toward more space and clamps both axes with CSS zoom and RTL', () => {
  const { app } = fixture()
  const rect = { left: 120, right: 360, top: 60, bottom: 114 }
  const place = (bounds, rtl) => app.placement(bounds, 200, 284, 600, 450, rtl, 1.5)
  assert.deepEqual({ ...place(rect, false) }, { left: 80, top: 81, up: false, maxHeight: 211 })
  assert.equal(place(rect, true).left, 40)
  assert.equal(place({ ...rect, right: 140 }, true).left, 8)
  assert.deepEqual({ ...place({ ...rect, left: 480, top: 360, bottom: 414 }, false) },
    { left: 192, top: 8, up: true, maxHeight: 227 })
})

for (const owner of ['body', 'dialog', 'popover']) {
  test('opens a single manual listbox in the ' + owner + ' and closes on Escape', () => {
    const { app, select, trigger, menu, key, changes, document } = fixture(owner)
    assert.ok(select.hidden)
    assert.equal(select.tabIndex, -1)
    assert.equal(select.getAttribute('aria-hidden'), 'true')
    assert.equal(select.labels[0].htmlFor, trigger.id)
    assert.equal(trigger.getAttribute('aria-label'), 'Quality')
    assert.ok(key('Enter'))
    assert.equal(menu().popover, 'manual')
    assert.ok(menu().shown)
    assert.equal(trigger.getAttribute('aria-controls'), menu().id)
    assert.equal(app.dropdownTarget(select), trigger)
    key('End')
    key('Escape')
    assert.equal(menu(), undefined)
    assert.equal(trigger.getAttribute('aria-expanded'), 'false')
    assert.equal(document.activeElement, trigger)
    assert.deepEqual(changes, [])
  })
}

test('keyboard navigation skips disabled entries, preserves duplicate values and dispatches once', () => {
  const { key, active, changes, select, trigger } = fixture()
  let direct = 0
  select.onchange = () => direct++
  key('ArrowUp')
  key('ArrowDown')
  assert.equal(active(), 'dropdown-option-2')
  key('ArrowUp')
  assert.equal(active(), 'dropdown-option-0')
  key('End')
  key('Home')
  key('ArrowDown')
  key(' ')
  assert.equal(trigger.children[0].textContent, 'Alpha')
  assert.deepEqual(changes, [['change', 2, 'same']])
  key('Enter')
  key('Enter')
  assert.equal(direct, 1)
  assert.equal(changes.length, 1)
})

test('named groups keep headers out of selection and highlight native indices across hidden and disabled groups', () => {
  const { app, key, menu, active, select, changes } = fixture()
  const group = (label, indices, attrs = {}) => {
    const node = Object.assign(new app.HTMLOptGroupElement(), { label }, attrs)
    for (const index of indices) node.append(select.options[index])
    return node
  }
  select.children = [select.options[0], group('16:9', [1, 2]), group('Hidden', [3], { hidden: true }),
    group('21:9', [4], { disabled: true }), group('32:9', [5])]
  key('Enter')
  const [auto, first, disabled, last] = menu().children
  assert.equal(menu().children.length, 4)
  assert.equal(auto.getAttribute('role'), 'option')
  assert.equal(first.className, 'dropdown-group')
  assert.equal(first.getAttribute('role'), 'group')
  const [header, absent, alpha] = first.children
  assert.equal(header.textContent, '16:9')
  assert.equal(header.className, 'dropdown-group-label')
  assert.equal(header.getAttribute('role'), 'presentation')
  assert.equal(first.getAttribute('aria-labelledby'), header.id)
  assert.notEqual(header.id, last.children[0].id)
  assert.equal(disabled.getAttribute('aria-disabled'), 'true')
  assert.equal(disabled.children[1].getAttribute('aria-disabled'), 'true')
  assert.equal(absent.getAttribute('aria-disabled'), 'true')
  for (const target of [header, disabled.children[1]]) {
    const click = new Event('click')
    Object.defineProperty(click, 'target', { value: target })
    menu().dispatchEvent(click)
    assert.equal(active(), auto.id)
  }
  key('ArrowDown')
  assert.equal(active(), alpha.id)
  assert.ok(alpha.classList.active)
  key('ArrowDown')
  assert.equal(active(), last.children[1].id)
  assert.equal(alpha.classList.active, false)
  key('ArrowUp')
  assert.equal(active(), alpha.id)
  key('Home')
  assert.equal(active(), auto.id)
  key('End')
  assert.equal(active(), last.children[1].id)
  key('a')
  assert.equal(active(), auto.id)
  key('l')
  assert.equal(active(), alpha.id)
  key(' ')
  assert.deepEqual(changes, [['change', 2, 'same']])
})

test('closed Settings steppers reserve shortcuts for the row and open on Enter, Space or Alt+Down', () => {
  const { key, trigger, menu, active } = fixture()
  trigger.closest = selector => selector === '#settings-content .setting-row' ? trigger : null
  for (const shortcut of ['ArrowUp', 'ArrowDown', 'r', 'Home', 'End', 'e']) {
    assert.equal(key(shortcut, 100, { stopImmediatePropagation: assert.fail }), false)
    assert.equal(menu(), undefined)
  }
  for (const open of ['Enter', ' ', 'ArrowDown']) {
    assert.ok(key(open, 200, { altKey: open === 'ArrowDown' }))
    assert.ok(menu())
    key('ArrowDown')
    assert.equal(active(), 'dropdown-option-2')
    key('Escape')
  }
})

test('opening inside a dialog survives WebKit without :popover-open', () => {
  const { trigger, menu, key } = fixture('dialog')
  const closest = trigger.closest.bind(trigger)
  trigger.closest = selector => {
    if (selector.includes(':popover-open')) throw new SyntaxError()
    return closest(selector)
  }
  key('Enter')
  assert.ok(menu())
})

test('empty profile command preserves handler focus and synchronous rollback', () => {
  const { select, key, menu, trigger, document } = fixture('popover')
  const editor = {}
  select.onchange = () => {
    assert.equal(select.options[select.selectedIndex].value, '')
    select.selectedIndex = 0
    document.activeElement = editor
  }
  key(' ')
  const row = menu().children.at(-1)
  const click = new Event('click', { bubbles: true })
  Object.defineProperty(click, 'target', { value: row })
  let stopped = false
  click.stopPropagation = () => { stopped = true }
  menu().dispatchEvent(click)
  assert.ok(stopped)
  assert.equal(document.activeElement, editor)
  assert.equal(trigger.children[0].textContent, 'Auto')
  assert.equal(menu(), undefined)
})

test('type-ahead cycles repeated letters, extends prefixes and times out', () => {
  const { key, active } = fixture()
  key('a')
  assert.equal(active(), 'dropdown-option-2')
  key('A', 200)
  assert.equal(active(), 'dropdown-option-3')
  key('l', 300)
  key('p', 400)
  key('h', 500)
  assert.equal(active(), 'dropdown-option-2')
  key('n', 1200)
  assert.equal(active(), 'dropdown-option-5')
})

test('numeric resolution labels stay LTR in an RTL menu and trigger, including benchmark fields', () => {
  const { select, key, trigger, menu } = fixture()
  select.dataset.benchField = 'resolution'
  key('Enter')
  const label = menu().children[4].children[0]
  assert.equal(label.tag, 'bdi')
  assert.equal(label.dir, 'ltr')
  assert.equal(menu().children[0].children[0].dir, 'auto')
  key('End')
  key('ArrowUp')
  key('Enter')
  assert.equal(trigger.children[0].dir, 'ltr')
  assert.equal(trigger.children[0].textContent, '3440×1440')
})

test('async rollback, option replacement and disablement resync without saving', async () => {
  const { app, key, select, trigger, changes, menu } = fixture()
  key('End')
  key('Enter')
  await Promise.resolve()
  select.selectedIndex = 0
  app.syncDropdowns(select)
  assert.equal(trigger.children[0].textContent, 'Auto')
  select.options[0].label = '<new>'
  app.mutate([{ target: select, type: 'childList' }])
  assert.equal(trigger.children[0].textContent, '<new>')
  key('Enter')
  select.disabled = true
  app.mutate([{ target: select, type: 'attributes', attributeName: 'disabled' }])
  assert.equal(trigger.disabled, true)
  assert.equal(menu(), undefined)
  assert.deepEqual(changes, [['change', 5, '']])
})

test('custom selection, repeat suppression, Tab traversal and detached pane cleanup', () => {
  const { app, key, select, menu, active, trigger, changes, root } = fixture()
  select.selectedIndex = -1
  key('Enter')
  assert.equal(active(), 'dropdown-option-0')
  key('Enter', 200, { repeat: true })
  assert.ok(menu())
  assert.equal(key('Tab', 250, { shiftKey: true }), false)
  assert.equal(menu(), undefined)
  key('Enter')
  app.closeDropdown(root)
  assert.equal(menu(), undefined)
  key('Enter')
  trigger.isConnected = false
  app.mutate([])
  assert.equal(menu(), undefined)
  assert.deepEqual(changes, [])
})

test('generated picker keeps Custom, caption, pips and step buttons in sync', () => {
  const { app, trigger, select, key } = fixture()
  const caption = new app.Element(), pips = new app.Element()
  const previous = {}, next = {}
  const picker = Object.assign(new app.Element(), {
    querySelector: selector => selector === '.pips' ? pips : caption,
    querySelectorAll: () => [previous, next],
  })
  trigger.closest = selector => selector === '.picker' ? picker : null
  select.selectedIndex = -1
  app.syncDropdowns(select)
  assert.equal(caption.textContent, 'Custom')
  assert.equal(pips.children.length, select.length + 1)
  assert.equal(pips.children.at(-1).classList.on, true)
  key('ArrowDown')
  key('Enter')
  assert.equal(caption.textContent, 'Auto')
  assert.equal(pips.children.length, select.length)
  assert.ok(previous.disabled)
  assert.equal(next.disabled, false)
  key('End')
  key('Enter')
  assert.ok(next.disabled)
  assert.equal(previous.disabled, false)
})

test('outside press, owning popover dismissal, resize and blur close without changing selection', () => {
  const { key, menu, app, portal, document, changes } = fixture('popover')
  for (const [target, type] of [[document, 'pointerdown'], [portal, 'beforetoggle'], [app.window, 'resize'],
    [app.window, 'scroll'], [app.window, 'blur']]) {
    key('Enter')
    assert.ok(menu())
    target.dispatchEvent(Object.assign(new Event(type), { newState: 'closed' }))
    assert.equal(menu(), undefined)
  }
  assert.deepEqual(changes, [])
})

test('a change handler can replace the entire pane and move focus during commit', () => {
  const { select, key, menu, trigger, document, changes } = fixture()
  const replacement = {}
  select.onchange = () => {
    assert.equal(menu(), undefined)
    trigger.isConnected = select.isConnected = false
    document.activeElement = replacement
  }
  key('End')
  key('Enter')
  assert.equal(document.activeElement, replacement)
  assert.deepEqual(changes, [['change', 5, '']])
})
