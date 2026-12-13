// Run with node tests/check_explorer.mjs docs/delay/explorer.html
import { readFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import vm from 'node:vm';

const html = readFileSync(process.argv[2], 'utf8');
const source = html.split('<script>')[1].split('</script>')[0];
class Element {
  children = [];
  value = '';
  style = {};
  add(option) { if (!this.children.length) this.value = option.value; this.append(option); }
  append(child) { this.children.push(child); }
  replaceChildren() { this.children = []; }
  setAttribute(name, value) { this[name] = value; }
  getContext() { return {fillRect() {}}; }
}
const elements = Object.fromEntries([...html.matchAll(/id="(\w+)"/g)].map(m=>[m[1],new Element()]));
elements.delay.value = '1';
const scope = vm.createContext({
  document: { getElementById: id=>elements[id], createElement: ()=>new Element() },
  Option: class { constructor(label,value) { this.value = value; } }
});
vm.runInContext(source,scope);
const data = vm.runInContext("data",scope);
assert.equal(elements.map.children.length,Object.keys(data.rules).length);
assert.equal(elements.bits.children.length,8);
for (const [id,[learned,mask,accuracy]] of Object.entries(data.rules)) {
  let errors=0;
  for (const initial of data.initial) {
    // No memorization and no answers reproduces the raw neural atlas.
    const result=scope.forecast(initial,+id,learned,0,data.steps,data.steps,data.periodic);
    for (const line of result.errors) for (const cell of line) errors+=cell;
  }
  const recovered=1-errors/(data.initial.length*data.initial[0].length*data.steps);
  assert.ok(Math.abs(accuracy-recovered)<1e-6,"rule "+id);
  elements.rule.value=id;
  elements.delay.value='0';
  elements.rule.oninput();
  assert.match(elements.stats.innerHTML,/Final accuracy<\/small><strong>100\.0%/);
}
console.log('Validated',elements.map.children.length,'rules and',data.initial.length,'initial states each');
