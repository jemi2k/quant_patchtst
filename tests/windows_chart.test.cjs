const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function renderer() {
    const sandbox = vm.createContext({
        document:{getElementById:()=>({})}, LightweightCharts:{},
        QWebChannel:class {}, qt:{webChannelTransport:{}}
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname,
        '../quant_patchtst/workstation/windows/assets/chart.js'),'utf8'),sandbox);
    return s=>vm.runInContext(s,sandbox);
}

test('equal-time decisions retain distinct DIB keys and available heads',()=>{
    const run=renderer();
    run(`axis='dib'; seconds=60; byKey=new Map([[95,{utc:119999}],[96,{utc:119999}]]);
         decisions.set(1,{idx:95,decision_time:119999,scores:{long:.2,short:.4}});
         decisions.set(2,{idx:96,decision_time:119999,scores:{short:.3}});
         plugin={setMarkers:items=>globalThis.output=items}; markers();`);
    assert.equal(run('output.map(m=>m.id).join()'),'long-95,short-95,short-96');
    assert.equal(run("output[0].position"),'belowBar');
    assert.equal(run("output[1].position"),'aboveBar');
});

test('time markers group by available head, respect UTC boundary, never snap across missing candles',()=>{
    const run=renderer();
    run(`axis='time'; seconds=60; byKey=new Map([[60,{}],[120,{}]]);
         [119998,119999,120000,180000].forEach((t,i)=>decisions.set(i,
              {idx:95+i,decision_time:t,scores:{long:.2}}));
         plugin={setMarkers:items=>globalThis.output=items}; markers();`);
    assert.equal(run("output.map(m=>m.id).join()"),'long-60,long-120');
    assert.equal(run("glyphs.get('long-60').map(x=>x.idx).join()"),'95,96');
    assert.equal(run("glyphs.get('long-120')[0].idx"),97);
    assert.equal(run("markerKey(decisions.get(3))"),null);
});

test('applied overlays use execution IDs on DIBs and the entry instant on time charts',()=>{
    const run=renderer();
    run(`axis='dib'; completedIndex=97; ordered=[{time:96,first_agg_id:9,last_agg_id:10},{time:97,first_agg_id:11,last_agg_id:20}];`);
    assert.equal(run("entrySlot({entry_id:11})"),1);
    assert.equal(run("entrySlot({entry_id:21})"),2);
    run("completedIndex=98");
    assert.equal(run("entrySlot({entry_id:21})"),null);
    run("axis='time';seconds=60;ordered=[{time:60}];byKey=new Map([[60,{}]])");
    assert.equal(run("entrySlot({entry_time:90000})"),.5);
    assert.equal(run("entrySlot({entry_time:120000})"),null);
    assert.equal(run("percent(.29)"),'29.0%');
});
