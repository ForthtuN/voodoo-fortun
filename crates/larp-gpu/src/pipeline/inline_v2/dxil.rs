//! A restricted editor for the native emitter's unabbreviated LLVM 3.7
//! records. Only change the source of selected handles. All resource
//! operations and annotations, lane operations, signatures and CFG survive.
//! Insert a straight-line uniform prelude so all original instruction IDs
//! move by the same delta, even on backward edges and forward phi operands.
use super::*;

type Record = (u64, Vec<u64>);
#[derive(Default)]
struct Bits {
    data: Vec<u32>,
    at: usize,
}
impl Bits {
    fn take(&mut self, n: usize) -> Option<u64> {
        let i = self.at / 32;
        let shift = self.at % 32;
        self.at += n;
        let pair =
            u64::from(*self.data.get(i)?) | (u64::from(self.data.get(i + 1).copied().unwrap_or_default()) << 32);
        Some((pair >> shift) & ((1 << n) - 1))
    }
    fn read(&mut self, n: usize) -> Option<u64> {
        let mut v = 0;
        for i in (0..64).step_by(n - 1) {
            let w = self.take(n)?;
            let more = 1 << (n - 1);
            v |= (w & (more - 1)) << i;
            if w < more {
                return Some(v);
            }
        }
        None
    }
    fn push(&mut self, n: usize, v: u64) {
        let i = self.at / 32;
        let shift = self.at % 32;
        self.at += n;
        self.data.resize(self.at.div_ceil(32), 0);
        self.data[i] |= (v << shift) as u32;
        if shift + n > 32 {
            self.data[i + 1] |= (v >> (32 - shift)) as u32
        }
    }
    fn put(&mut self, n: usize, mut v: u64) {
        let more = 1 << (n - 1);
        while v >= more {
            self.push(n, more | (v & (more - 1)));
            v >>= n - 1;
        }
        self.push(n, v)
    }
    fn align(&mut self) {
        self.at = self.at.next_multiple_of(32)
    }
    fn record(&mut self, w: usize) -> Option<Record> {
        let code = self.read(6)?;
        let n = usize::try_from(self.read(6)?).ok()?;
        if n > self.data.len() * 6 || w < 2 {
            return None;
        }
        Some((code, (0..n).map(|_| self.read(6)).collect::<Option<_>>()?))
    }
    fn emit(&mut self, w: usize, (code, a): &Record) {
        self.push(w, 3);
        self.put(6, *code);
        self.put(6, a.len() as u64);
        for &v in a {
            self.put(6, v)
        }
    }
}
struct Block {
    kind: u64,
    width: usize,
    records: Vec<Record>,
}
fn parse(data: &[u8]) -> Option<Vec<Block>> {
    let mut b = Bits {
        data: data.chunks_exact(4).map(word).collect(),
        at: 32,
    };
    if b.take(2)? != 1 || b.read(8)? != 8 || b.read(4)? != 3 {
        return None;
    }
    b.at = 96;
    let mut blocks = Vec::<Block>::new();
    loop {
        match b.take(3)? {
            0 => break,
            3 => {
                if blocks.last().is_none_or(|p| p.kind != 8) {
                    blocks.push(Block {
                        kind: 8,
                        width: 3,
                        records: vec![],
                    })
                }
                blocks.last_mut()?.records.push(b.record(3)?);
            }
            1 => {
                let kind = b.read(8)?;
                let width = b.read(4)? as usize;
                if !matches!(kind, 9 | 10 | 11 | 12 | 14 | 15 | 17) || !(2..=8).contains(&width) {
                    return None;
                }
                b.align();
                let size = b.take(32)? as usize;
                let end = b.at + size * 32;
                let mut records = Vec::new();
                loop {
                    match b.take(width)? {
                        0 => break,
                        3 => records.push(b.record(width)?),
                        _ => return None,
                    }
                }
                b.align();
                if end != b.at {
                    return None;
                }
                blocks.push(Block { kind, width, records });
            }
            _ => return None,
        }
    }
    b.align();
    (b.at == data.len() * 8).then_some(blocks)
}
fn write(blocks: Vec<Block>) -> Vec<u8> {
    let mut b = Bits::default();
    b.push(32, 0xdec04342);
    b.push(2, 1);
    b.put(8, 8);
    b.put(4, 3);
    b.align();
    b.push(32, 0);
    for p in blocks {
        if p.kind == 8 {
            for r in &p.records {
                b.emit(3, r)
            }
            continue;
        }
        b.push(3, 1);
        b.put(8, p.kind);
        b.put(4, p.width as u64);
        b.align();
        let at = b.at / 32;
        b.push(32, 0);
        for r in &p.records {
            b.emit(p.width, r)
        }
        b.push(p.width, 0);
        b.align();
        b.data[at] = (b.data.len() - at - 1) as u32;
    }
    b.push(3, 0);
    b.align();
    b.data[2] = (b.data.len() - 3) as u32;
    b.data.into_iter().flat_map(u32::to_le_bytes).collect()
}
fn name(a: &[u64], s: &str) -> bool {
    a.iter().copied().eq(s.bytes().map(u64::from))
}

struct Constants {
    first: u64,
    types: Vec<u64>,
    records: Vec<Record>,
    i32_ty: u64,
}
impl Constants {
    fn get(&self, id: u64) -> Option<&Record> {
        self.records.get(id.checked_sub(self.first)? as usize)
    }
    fn int(&self, id: u64) -> Option<u64> {
        let (4, a) = self.get(id)? else { return None };
        let &v = a.first()?;
        (v & 1 == 0).then_some(v >> 1)
    }
    fn fields(&self, id: u64) -> Option<Vec<u64>> {
        let (7, a) = self.get(id)? else { return None };
        a.iter().map(|&k| self.int(k)).collect()
    }
    fn add(&mut self, ty: u64, r: Record) -> u64 {
        let id = self.first + self.records.len() as u64;
        self.records.push(r);
        self.types.push(ty);
        id
    }
    fn integer(&mut self, v: u64) -> u64 {
        self.add(self.i32_ty, (4, vec![v * 2]))
    }
    fn serialize(self) -> Vec<Record> {
        let mut out = vec![];
        let mut last = None;
        for (t, r) in self.types.into_iter().zip(self.records) {
            if last != Some(t) {
                out.push((1, vec![t]));
                last = Some(t)
            }
            out.push(r);
        }
        out
    }
}
fn md(a: &[Record], id: u64) -> Option<&Vec<u64>> {
    Some(&a.get(id.checked_sub(1)? as usize)?.1)
}
fn node(a: &mut [Record], id: u64) -> Option<&mut Vec<u64>> {
    Some(&mut a.get_mut(id.checked_sub(1)? as usize)?.1)
}
fn named(a: &[Record], s: &str) -> Option<u64> {
    let i = a.iter().position(|(k, v)| *k == 4 && name(v, s))?;
    Some(a.get(i + 1)?.1.first()? + 1)
}
fn reflect(
    m: &mut Vec<Record>,
    k: &mut Constants,
    moves: &[Move],
    old: u64,
    size: u64,
    i64_ty: u64,
) -> Option<()> {
    let root = named(m, "dx.resources")?;
    let entry = named(m, "dx.entryPoints")?;
    let mut next = m.iter().position(|x| x.0 == 4)?;
    let mut append = |m: &mut Vec<Record>, r: Record| {
        m.insert(next, r);
        next += 1;
        next as u64
    };
    let val = |m: &[Record], k: &Constants, id| k.int(*md(m, id)?.get(1)?);
    let cbvs = md(m, root)?[2];
    let b0 = md(m, cbvs)?[0];
    let desc = md(m, b0)?;
    if val(m, k, desc[3])? != 0 || val(m, k, desc[4])? != 0 || val(m, k, desc[6])? != old {
        return None;
    }
    let sz = append(m, (2, vec![k.i32_ty, k.integer(size)]));
    node(m, b0)?[6] = sz;
    let mut found = vec![false; moves.len()];
    for class in 0..2 {
        let list = md(m, root)?[class];
        if list == 0 {
            continue;
        }
        let mut kept = Vec::new();
        let ordinals = md(m, list)?
            .iter()
            .map(|&id| md(m, id)?.first().copied())
            .collect::<Option<Vec<_>>>()?;
        for id in md(m, list)?.clone() {
            let d = md(m, id)?;
            let space = val(m, k, d[3])?;
            let reg = val(m, k, d[4])?;
            if let Some(i) = moves
                .iter()
                .position(|v| space == 2 && u64::from(v.reg) == reg && usize::from(v.uav) == class)
            {
                if found[i] || val(m, k, d[5])? != 1 || val(m, k, d[6])? != u64::from(moves[i].shape & 127) {
                    return None;
                }
                found[i] = true;
            } else {
                let ordinal = ordinals[kept.len()];
                node(m, id)?[0] = ordinal;
                kept.push(id);
            }
        }
        if kept.is_empty() {
            node(m, root)?[class] = 0
        } else {
            *node(m, list)? = kept
        }
    }
    if found.contains(&false) {
        return None;
    }
    let mut props = md(m, entry)?[4];
    if props == 0 {
        props = append(m, (3, vec![]));
        node(m, entry)?[4] = props;
    }
    let flags = md(m, props)?.first().is_some_and(|&id| val(m, k, id) == Some(0));
    let prev = if flags { val(m, k, md(m, props)?[1])? } else { 0 };
    // Atomic operations on heap handles and >8 UAVs need different
    // feature accounting. Leave those modules entirely on the old path.
    if prev & ((1 << 15) | (1 << 27) | (1 << 32)) != 0 {
        return None;
    }
    let f = k.add(i64_ty, (4, vec![(prev | (1 << 30)) * 2]));
    let id = append(m, (2, vec![i64_ty, f]));
    if flags {
        node(m, props)?[1] = id
    } else {
        let zero = append(m, (2, vec![k.i32_ty, k.integer(0)]));
        node(m, props)?.splice(..0, [zero, id]);
    }
    Some(())
}

fn resize_user_array(
    types: &mut Vec<Record>,
    indices: &mut Vec<usize>,
    array: u64,
    constants: &mut Block,
    mds: &mut Block,
    size: u64,
) {
    let index = indices[array as usize];
    if constants.records.iter().any(|(code, a)| *code == 1 && a[0] == array) {
        let original = indices.len() as u64;
        indices.push(types.len());
        types[0].1[0] += 1;
        types.push(types[index].clone());
        for (code, a) in &mut constants.records {
            if *code == 1 && a[0] == array {
                a[0] = original;
            }
        }
        for (code, a) in &mut mds.records {
            if *code == 2 && a[0] == array {
                a[0] = original;
            }
        }
    }
    types[index].1[0] = size;
}

#[test]
fn shared_view_id_state_keeps_its_array_length() {
    let mut types = vec![(1, vec![2]), (7, vec![32]), (11, vec![12, 0])];
    let mut indices = vec![1, 2];
    let mut constants = Block {
        kind: 11,
        width: 4,
        records: vec![(1, vec![1]), (7, vec![0; 12])],
    };
    let mut mds = Block {
        kind: 15,
        width: 3,
        records: vec![(2, vec![1, 23]), (3, vec![1])],
    };
    resize_user_array(&mut types, &mut indices, 1, &mut constants, &mut mds, 16);
    assert_eq!(types[0].1, [3]);
    assert_eq!(types[indices[1]].1, [16, 0]);
    assert_eq!(types[indices[2]].1, [12, 0]);
    assert_eq!(constants.records[0].1, [2]);
    assert_eq!(mds.records[0].1, [2, 23]);
    assert_eq!(mds.records[1].1, [1]);
}

// Module records are in the fixed order of bitcode::Module::write. We
// don't edit a module with unknown blocks, abbreviations or extra bodies.
fn specialize(blocks: &mut [Block], moves: &[Move], old: u64, size: u64, zero_row: Option<u32>) -> Option<()> {
    let [_, _, _, types, decls, constants, mds, _, symbols, body] = blocks else {
        return None;
    };
    if [
        types.kind,
        decls.kind,
        constants.kind,
        mds.kind,
        symbols.kind,
        body.kind,
    ] != [17, 8, 11, 15, 14, 12]
    {
        return None;
    }
    let types = &mut types.records;
    let mut indices = Vec::new();
    for (i, (code, _)) in types.iter().enumerate() {
        if !matches!(code, 1 | 19) {
            indices.push(i)
        }
    }
    let int_ty = |bits| {
        indices
            .iter()
            .position(|&i| types[i] == (7, vec![bits]))
            .map(|n| n as u64)
    };
    let int = int_ty(32)?;
    let bool_ty = int_ty(1)?;
    let wide = int_ty(64);
    let user = types.iter().position(|(code, a)| *code == 19 && name(a, "UserData"))?;
    let &[0, array] = types.get(user + 1)?.1.as_slice() else {
        return None;
    };
    let index = *indices.get(array as usize)?;
    if types[index] != (11, vec![old, int]) {
        return None;
    }
    // Other structures using this array would need a different layout.
    // Metadata constants can share it too (notably dx.viewIdState). Give
    // those uses their original type before changing the UserData layout.
    if old != size
        && types.iter().enumerate().any(|(i, (code, a))| {
            i != user + 1
                && match code {
                    8 => a.first() == Some(&array),
                    11 | 12 => a.get(1) == Some(&array),
                    18 | 20 | 21 => a[1..].contains(&array),
                    _ => false,
                }
        })
    {
        return None;
    }
    if old != size {
        resize_user_array(types, &mut indices, array, constants, mds, size);
    }
    let mut add_type = |r| {
        let id = indices.len() as u64;
        indices.push(types.len());
        types[0].1[0] += 1;
        types.push(r);
        id
    };
    let wide = wide.unwrap_or_else(|| add_type((7, vec![64])));
    let decl = &mut decls.records;
    let syms = &mut symbols.records;
    let find = |s: &str| {
        syms.iter()
            .find(|(code, a)| *code == 1 && name(&a[1..], s))
            .map(|r| r.1[0])
    };
    let binding = find("dx.op.createHandleFromBinding")?;
    let annotate = find("dx.op.annotateHandle")?;
    let load = find("dx.op.cbufferLoadLegacy.i32");
    let heap = find("dx.op.createHandleFromHeap");
    let functions: Vec<_> = decl
        .iter()
        .filter(|(code, _)| matches!(code, 7 | 8))
        .map(|x| x.1[0])
        .collect();
    let boundary = functions.len() as u64;
    let offset = u64::from(heap.is_none()) + u64::from(load.is_none());
    let mut funcs = functions;
    let handle = types[indices[funcs[binding as usize] as usize]].1[1];
    let cbuf = types
        .iter()
        .position(|(code, a)| *code == 19 && name(a, "dx.types.CBufRet.i32"))
        .and_then(|i| indices.iter().position(|&idx| idx == i + 1))? as u64;
    let mut declare = |name: &str, attr, signature: Vec<u64>| {
        let ty = (21, signature);
        let id = indices.iter().position(|&i| types[i] == ty).unwrap_or(indices.len()) as u64;
        if id == indices.len() as u64 {
            indices.push(types.len());
            types[0].1[0] += 1;
            types.push(ty);
        }
        let f = funcs.len() as u64;
        funcs.push(id);
        decl.push((8, vec![id, 0, 1, 0, attr, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        syms.push((1, std::iter::once(f).chain(name.bytes().map(u64::from)).collect()));
        f
    };
    let heap = heap.unwrap_or_else(|| {
        declare(
            "dx.op.createHandleFromHeap",
            1,
            vec![0, handle, int, int, bool_ty, bool_ty],
        )
    });
    let missing_load = load.is_none();
    let load = load.unwrap_or_else(|| declare("dx.op.cbufferLoadLegacy.i32", 3, vec![0, cbuf, int, handle, int]));
    if offset != 0 {
        for (_, a) in decl.iter_mut().filter(|r| r.0 == 7 && r.1[2] != 0) {
            a[2] += offset;
        }
        for (_, a) in mds.records.iter_mut().filter(|r| r.0 == 2 && r.1[1] >= boundary) {
            a[1] += offset;
        }
    }
    let mut k = Constants {
        first: boundary + offset,
        types: vec![],
        records: vec![],
        i32_ty: int,
    };
    let mut ty = 0;
    for (code, mut a) in std::mem::take(&mut constants.records) {
        match code {
            1 => {
                ty = a[0];
                continue;
            }
            7 => {
                for v in &mut a {
                    *v += offset
                }
            }
            3 | 4 | 6 => (),
            _ => return None,
        }
        k.add(ty, (code, a));
    }
    let old_first = k.first + k.records.len() as u64 - offset;
    reflect(&mut mds.records, &mut k, moves, old * 4, size * 4, wide)?;
    // Use the exact ResBind and ResourceProperties types already declared
    // for this stage. Change only the size on b0 annotations.
    let aggregate = |ty, fields: &[u64]| {
        (k.first..old_first + offset)
            .find(|&i| k.types[(i - k.first) as usize] == ty && k.fields(i).as_deref() == Some(fields))
    };
    let bind_ty = types[indices[funcs[binding as usize] as usize]].1[3];
    let props_ty = types[indices[funcs[annotate as usize] as usize]].1[4];
    let b0 = aggregate(bind_ty, &[0, 0, 0, 2])?;
    let props = aggregate(props_ty, &[13, old * 4])?;
    let zero = k.integer(0);
    let no = k.add(bool_ty, (4, vec![0]));
    let kind = k.integer(13);
    let bytes = k.integer(size * 4);
    let new_props = k.add(props_ty, (7, vec![kind, bytes]));
    let bind_op = k.integer(217);
    let annotate_op = k.integer(216);
    let heap_op = k.integer(218);
    let load_op = k.integer(59);
    let rows: Vec<_> = (0..size / 4).map(|r| k.integer(r)).collect();
    let start = k.first + k.records.len() as u64;
    let mut prefix = Vec::<Record>::new();
    let call = |p: &mut Vec<Record>, f: u64, args: &[u64]| {
        let id = start + p.len() as u64;
        let mut a = vec![0, 1 << 15, funcs[f as usize], id - f];
        a.extend(args.iter().map(|v| id - v));
        p.push((34, a));
        id
    };
    let h = call(&mut prefix, binding, &[bind_op, b0, zero, no]);
    let user = call(&mut prefix, annotate, &[annotate_op, h, new_props]);
    // Match user_at on NVIDIA (#2811). The one fixed load is the
    // runtime zero itself. Every graphics token uses a dynamic row.
    let runtime_zero = if let Some(index) = zero_row {
        let id = call(&mut prefix, load, &[load_op, user, *rows.get(index as usize / 4)?]);
        let z = start + prefix.len() as u64;
        prefix.push((26, vec![z - id, u64::from(index % 4)]));
        Some(z)
    } else {
        None
    };
    let mut tokens = vec![];
    let mut last = None;
    for v in moves {
        let row = rows[v.word as usize / 4];
        let id = match last {
            Some((r, id)) if r == row => id,
            _ => {
                let address = if let Some(z) = runtime_zero {
                    let id = start + prefix.len() as u64;
                    prefix.push((2, vec![id - row, id - z, 0]));
                    id
                } else {
                    row
                };
                call(&mut prefix, load, &[load_op, user, address])
            }
        };
        last = Some((row, id));
        let token = start + prefix.len() as u64;
        prefix.push((26, vec![token - id, u64::from(v.word % 4)]));
        tokens.push(token);
    }

    let delta = start + prefix.len() as u64 - old_first;
    let mut cursor = old_first;
    let mut created = std::collections::HashMap::new();
    let mut seen = vec![false; moves.len()];
    let mut annotated = vec![false; moves.len()];
    let mut resized = false;
    for (code, a) in &mut body.records {
        let id = cursor + delta;
        let relocate = |v: u64| {
            if v < boundary {
                v
            } else if v < old_first {
                v + offset
            } else {
                v + delta
            }
        };
        let refs = match *code {
            1 | 10 => continue,
            11 if a.len() == 1 => continue,
            11 => 2..3,
            2 | 28 | 38 | 44 => 0..2,
            3 | 20 | 26 => 0..1,
            29 | 46 => 0..3,
            34 => 3..a.len(),
            43 => 2..a.len(),
            16 => {
                for d in a[1..].iter_mut().step_by(2) {
                    if *d & 1 == 0 {
                        *d = 2 * (id - relocate(cursor.checked_sub(*d >> 1)?))
                    }
                }
                cursor += 1;
                continue;
            }
            _ => return None,
        };
        for d in a.get_mut(refs)? {
            *d = id - relocate(cursor.checked_sub(*d)?)
        }
        if *code == 34 {
            let callee = id - a[3];
            let ret = types[*indices.get(a[2] as usize)?].1[1];
            if types[*indices.get(ret as usize)?].0 != 2 {
                cursor += 1
            }
            if callee == binding {
                let fields = k.fields(id - a[5])?;
                let &[lo, hi, space, class] = fields.as_slice() else {
                    return None;
                };
                if space != 2 || class > 1 {
                    continue;
                }
                if let Some(i) = moves
                    .iter()
                    .position(|m| u64::from(m.reg) == lo && u64::from(m.uav) == class)
                {
                    if lo != hi || k.int(id - a[6])? != lo || k.int(id - a[7])? != 0 || k.int(id - a[4])? != 217 {
                        return None;
                    }
                    *a = vec![
                        0,
                        1 << 15,
                        funcs[heap as usize],
                        id - heap,
                        id - heap_op,
                        id - tokens[i],
                        id - no,
                        id - no,
                    ];
                    seen[i] = true;
                    created.insert(id, i);
                }
            } else if callee == annotate {
                if id - a[6] == props {
                    a[6] = id - new_props;
                    resized = true
                }
                if let Some(&i) = created.get(&(id - a[5])) {
                    let v = moves[i];
                    let fields = k.fields(id - a[6])?;
                    let &[p, q] = fields.as_slice() else { return None };
                    if p & 255 != u64::from(v.shape & 127)
                        || (p & 0x1000 != 0) != v.uav
                        || (q == 0x405) != (v.shape & 128 != 0)
                    {
                        return None;
                    }
                    annotated[i] = true;
                }
            }
        } else if !matches!(*code, 11 | 44) {
            cursor += 1
        }
    }
    if (!resized && !missing_load) || seen.contains(&false) || annotated.contains(&false) {
        return None;
    }
    body.records.splice(1..1, prefix);
    constants.records = k.serialize();
    Some(())
}
fn word(a: &[u8]) -> u32 {
    u32::from_le_bytes(a[..4].try_into().unwrap())
}
pub(super) fn rewrite(code: &[u8], moves: &[Move], old: u32, size: u32, zero_row: Option<u32>) -> Option<Vec<u8>> {
    let c = Container::parse(code).ok()?;
    let shader = c.part(FourCC::DXIL)?;
    let psv = c.part(FourCC::PSV0)?;
    let features = c.part(FourCC::SFI0)?;
    if shader.offset + 8 + shader.data.len() != code.len()
        || shader.data.len() < 36
        || shader.data[24..28] != *b"BC\xc0\xde"
        || psv.data.len() < 60
        || word(psv.data) != 48
        || word(&psv.data[56..]) != 24
        || features.offset >= psv.offset
        || features.data.len() != 8
        || psv.offset >= shader.offset
    {
        return None;
    }
    let mut blocks = parse(&shader.data[24..])?;
    specialize(&mut blocks, moves, old.into(), size.into(), zero_row)?;
    let bc = write(blocks);
    let n = word(&psv.data[52..]) as usize;
    let mut seen = vec![false; moves.len()];
    let start = psv.offset + 8 + 60;
    let mut out = code[..start].to_vec();
    for b in psv.data.get(60..60 + n * 24)?.chunks_exact(24) {
        let kind = word(b);
        if let Some(i) = moves.iter().position(|v| {
            word(&b[4..]) == 2 && word(&b[8..]) == u32::from(v.reg) && kind == if v.uav { 6 } else { 3 }
        }) {
            if seen[i] || word(&b[12..]) != word(&b[8..]) || word(&b[16..]) != u32::from(moves[i].shape & 127) {
                return None;
            }
            seen[i] = true;
        } else {
            out.extend(b)
        }
    }
    if seen.contains(&false) {
        return None;
    }
    out.extend(&code[start + n * 24..shader.offset + 32]);
    out.extend(&bc);
    let cut = moves.len() * 24;
    let len = out.len();
    let mut set = |i: usize, v: usize| out[i..i + 4].copy_from_slice(&(v as u32).to_le_bytes());
    set(features.offset + 8, (word(features.data) | 0x200_0000) as usize);
    for (i, p) in c.parts.iter().enumerate().filter(|(_, p)| p.offset > psv.offset) {
        set(32 + i * 4, p.offset - cut)
    }
    set(psv.offset + 4, psv.data.len() - cut);
    set(psv.offset + 60, n - moves.len());
    let at = shader.offset - cut;
    set(at + 4, 24 + bc.len());
    set(at + 12, 6 + bc.len() / 4);
    set(at + 28, bc.len());
    set(24, len);
    let digest = emit::container_digest(&out);
    out[4..20].copy_from_slice(&digest);
    Some(out)
}
