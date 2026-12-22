import type { Bindings } from '../../types'

// Bootstrap supplies singleKeyActions but no default bindings. Contract tests
// compare both the actions and every default with bindings.rs.
export const bindingDefaults: Omit<Bindings, 'enabled' | 'keys'> = {
  sensitivity: 0.135, nativeAim: true, aimSensitivity: 0.0015, invertY: false,
  menuMouse: true, prompts: 'auto', keyboardDriving: true, vehicleAutoCenter: 'auto',
  nativeActions: true, aircraftBumperYaw: false, aircraftTenkeyless: false, autoPadLayout: true, wheelWeaponSwitch: true, sprintMode: 'tap',
}

export const defaultKeys: Bindings['keys'] = {
  MoveUp: ['W'], MoveDown: ['S'], MoveLeft: ['A'], MoveRight: ['D'], Sprint: [],
  RT: ['Mouse1'], LT: ['Mouse2'], A: ['Shift', 'Enter'], B: ['R', 'Backspace'],
  X: ['Space', 'X'], Y: ['F'], LB: ['Tab'], RB: ['Q', 'Mouse5'], LS: ['Ctrl'], RS: ['C', 'Mouse3'],
  Menu: ['Esc'], View: ['V'], DpadUp: ['Up'], DpadDown: ['Down'], DpadLeft: ['Left'], DpadRight: ['E', 'Right'],
  Headlights: ['H'], QuickThrow: ['G'], SwitchShoulder: ['X'], Dive: ['Ctrl'], VehicleAim: ['Mouse2'],
  Horn: ['N'], Handbrake: ['Space'], AircraftYawLeft: ['Q'], AircraftYawRight: ['E'],
  AircraftRollLeft: [], AircraftRollRight: [], AircraftFire: [],
  AircraftPitchForward: ['Shift'], AircraftPitchBack: ['Ctrl'], AircraftGear: ['G'], Focus: ['CapsLock', 'Mouse4'],
  RightStickMouse: ['Alt'], LookUp: ['I'], LookDown: ['K'], LookLeft: ['J'], LookRight: ['L'],
}

export function bindingChanged(b: Bindings, key: string): boolean {
  if (Object.hasOwn(defaultKeys, key)) {
    const current = b.keys[key] ?? []
    return current.length !== defaultKeys[key].length || current.some((k, i) => k !== defaultKeys[key][i])
  }
  const prop = key as keyof typeof bindingDefaults
  return b[prop] !== bindingDefaults[prop]
}

export function resetBinding(b: Bindings, key: string): void {
  if (Object.hasOwn(defaultKeys, key)) b.keys[key] = [...defaultKeys[key]]
  else if (Object.hasOwn(bindingDefaults, key)) Object.assign(b, { [key]: bindingDefaults[key as keyof typeof bindingDefaults] })
}

// The launcher groups by control type. Runtime dispatch in gameinput/mnk.rs
// instead depends on the seat, aiming, swimming, menus and stick overrides.
const onFoot = ['foot', 'aim']
const movement = [...onFoot, 'swim', 'vehicle', 'boat', 'aircraft']
const driving = ['vehicle', 'boat']
const gameplay = [...onFoot, ...driving]
const navigation = [...gameplay, 'menu']
export const actionContexts: Record<string, string[]> = {
  MoveUp: movement, MoveDown: movement, MoveLeft: movement, MoveRight: movement,
  Sprint: onFoot, RT: movement, LT: onFoot, A: [...onFoot, 'menu'], B: navigation,
  X: ['foot', 'boat'], Y: movement, LB: gameplay, RB: gameplay, LS: onFoot, RS: gameplay,
  Menu: [...movement, 'menu'], View: movement, DpadUp: navigation, DpadDown: navigation,
  DpadLeft: navigation, DpadRight: navigation,
  Headlights: driving, QuickThrow: onFoot, SwitchShoulder: ['aim'], Dive: ['swim'], VehicleAim: driving,
  Horn: driving, Handbrake: ['vehicle'], AircraftYawLeft: ['aircraft'], AircraftYawRight: ['aircraft'],
  AircraftRollLeft: ['aircraft'], AircraftRollRight: ['aircraft'], AircraftFire: ['aircraft'],
  AircraftPitchForward: ['aircraft'], AircraftPitchBack: ['aircraft'], AircraftGear: ['aircraft'],
  Focus: gameplay, RightStickMouse: ['stick'], LookUp: ['stick'], LookDown: ['stick'], LookLeft: ['stick'], LookRight: ['stick'],
}

// The backend canonicalizes spelling but preserves hexadecimal virtual keys.
const virtualKeys: Record<string, number> = {
  MOUSE1: 1, MOUSE2: 2, MOUSE3: 4, MOUSE4: 5, MOUSE5: 6, BACKSPACE: 8, TAB: 9, ENTER: 13,
  WHEELUP: 14, WHEELDOWN: 15, // Synthetic keys in gameinput/mnk.rs.
  SHIFT: 16, CTRL: 17, ALT: 18, CAPSLOCK: 20, ESC: 27, SPACE: 32, PAGEUP: 33, PAGEDOWN: 34,
  END: 35, HOME: 36, LEFT: 37, UP: 38, RIGHT: 39, DOWN: 40, INSERT: 45, DELETE: 46,
  LSHIFT: 160, RSHIFT: 161, LCTRL: 162, RCTRL: 163, LALT: 164, RALT: 165,
}

export function bindingKeyId(token: string): number | string {
  const key = token.toUpperCase()
  if (/^F([1-9]|1[0-2])$/.test(key)) return 111 + Number(key.slice(1))
  if (/^NUM\d$/.test(key)) return 96 + Number(key.slice(3))
  if (key.length === 1) return key.charCodeAt(0)
  return /^0X[0-9A-F]{1,2}$/.test(key) ? Number(key) : virtualKeys[key] ?? key
}

// Only conflict checks expand a generic modifier into both sides.
function codes(token: string): (number | string)[] {
  const vk = bindingKeyId(token)
  if (typeof vk === 'number' && vk >= 16 && vk <= 18) return [160 + (vk - 16) * 2, 161 + (vk - 16) * 2]
  return [vk]
}

export type BindingConflict = { index: number; others: string[] }

export function bindingConflicts(keys: Bindings['keys'], single: string[]): Map<string, BindingConflict[]> {
  const result = new Map<string, BindingConflict[]>()
  const slots = Object.entries(keys).flatMap(([action, list]) =>
    (single.includes(action) ? list.slice(0, 1) : list).map((token, index) => ({
      action, index, keys: codes(token), contexts: actionContexts[action] ?? [],
    })))
  for (const slot of slots) {
    const others = slots.filter(other => other.action !== slot.action &&
      slot.keys.some(code => other.keys.includes(code)) &&
      slot.contexts.some(ctx => other.contexts.includes(ctx)))
    if (!others.length) continue
    const conflicts = result.get(slot.action) ?? []
    conflicts.push({ index: slot.index, others: [...new Set(others.map(o => o.action))] })
    result.set(slot.action, conflicts)
  }
  return result
}
