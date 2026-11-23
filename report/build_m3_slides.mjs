// Local editable PowerPoint fallback. Requires the bundled Artifact Tool runtime.
import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';

const workspaceDir = process.cwd();
const moduleRoot = process.env.M3_NODE_MODULES;
const SKILL_DIR = process.env.M3_PRESENTATION_SKILL;
if (!moduleRoot || !SKILL_DIR || !process.env.M3_RUNTIME_PYTHON) {
  throw new Error('Set M3_NODE_MODULES, M3_PRESENTATION_SKILL and M3_RUNTIME_PYTHON to the bundled runtime paths.');
}
const require = createRequire(path.join(moduleRoot, '__entry__.js'));
process.env.RUNTIME_NODE_MODULES ??= moduleRoot;
const {Presentation, PresentationFile, FileBlob} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation, applyPresentationChartFont} = await import(pathToFileURL(path.join(SKILL_DIR,'container_tools/artifact_tool_utils.mjs')).href);
const data = JSON.parse(await fs.readFile(process.env.M3_SUMMARY_PATH || 'report/m3_summary.json','utf8'));
const build = path.resolve(process.env.M3_BUILD_DIR || path.join(workspaceDir,'tmp/m3_deck'));
await fs.mkdir(build,{recursive:true});
await fs.mkdir('report/slides',{recursive:true});
const sourcePath = process.env.M3_SOURCE_PPTX;
const presentation = sourcePath ? await PresentationFile.importPptx(await FileBlob.load(sourcePath)) : Presentation.create({slideSize:{width:1280,height:720}});
const sourceSlideCount=sourcePath?presentation.slides.items.length:0;
if(sourcePath){
  if(![7,8].includes(sourceSlideCount))throw new Error('Append mode expects the seven- or eight-slide M3 deck; omit M3_SOURCE_PPTX for a full rebuild.');
  for(const [index,slide] of presentation.slides.items.entries()){
    const png=await presentation.export({slide,format:'png',scale:1});
    await fs.writeFile(path.join(build,`before-slide-${index+1}.png`),new Uint8Array(await png.arrayBuffer()));
  }
}
const color={ink:'#182D25',sub:'#40544A',green:'#377657',blue:'#2C64B6',orange:'#C07B32',paper:'#F7F7F3',grid:'#D5DDD8'};
function text(slide,value,x,y,w,h,size=28,bold=false,fill=color.ink){
  const shape=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  shape.text=value; shape.text.style={fontFamily:'Arial',fontSize:size,bold,color:fill}; return shape;
}
function page(title,subtitle=''){
  const s=presentation.slides.add();s.background.fill=color.paper;
  text(s,title,64,42,1150,76,42,true);
  if(subtitle)text(s,subtitle,68,120,1140,60,22,false,color.sub);
  return s;
}
function note(s,body,source='Sources: report/m3_summary.json; report/05_capacity.md; results/m3_complete. Freeze commit: '+data.audit.freeze_commit){s.speakerNotes.text=body+'\nEditable chart values use ten significant figures; source JSON retains full float64 precision.\n'+source+'\nFashion-MNIST publisher: https://github.com/zalandoresearch/fashion-mnist';}
function footer(s,value){text(s,value,70,642,1140,58,18,false,color.sub);}
// Excel chart snapshots use ten significant figures; source JSON keeps float64.
function series(name,values,fill){return {name,values:values.map(v=>Number(v.toPrecision(10))),smooth:false,fill,line:{fill,width:3},marker:{symbol:'circle',size:6,fill}};}
function chart(s,categories,seriesData,yTitle,{percent=false,xTitle='Hidden width m',height=430}={}){
  const c=s.charts.add('line',{position:{left:64,top:184,width:1150,height},categories,
    series:seriesData,lineOptions:{smooth:false},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{typeface:'Arial',fontSize:18}},
    titlePlacement:'none',chartFill:color.paper,plotAreaFill:color.paper,
    xAxis:{textStyle:{typeface:'Arial',fontSize:20},title:{text:xTitle,textStyle:{typeface:'Arial',fontSize:20}}},
    yAxis:{title:{text:yTitle,textStyle:{typeface:'Arial',fontSize:20}},numberFormatCode:percent?'0%':'0.000',
      textStyle:{typeface:'Arial',fontSize:19},majorGridlines:{fill:color.grid,width:1},...(percent?{min:0,max:1}: {})}});
  applyPresentationChartFont(c,{fontFamily:'Arial'});return c;
}
if(!sourcePath){
const cover=page('Neural Network Capacity');
text(cover,'and Generalization',64,105,1150,78,42,true);
text(cover,'Project 9 · M3',68,207,1130,65,30,true,color.green);
text(cover,'Width, training size and controlled diagnoses',68,310,1110,100,37);
text(cover,'NumPy implementation\nTeacher–student regression and Fashion-MNIST',70,458,1110,105,27,false,color.sub);
footer(cover,'Measured results · 3 data samples × 2 initializations per cell');
note(cover,'Introduce your capacity question and your contribution. Explain that shared infrastructure was completed to run the experiments. Do not claim that M4/M5 sections are complete.');

const design=page('Experimental design','Change width and sample size separately; keep tuning and test evaluation separate');
text(design,'Width sweep',72,210,510,46,32,true,color.green);
text(design,'m = 1, 4, 16, 64, 256\nn = 1,000 on both tasks',72,276,520,120,30);
text(design,'Training size sweep',690,210,500,46,32,true,color.green);
text(design,'n = 100, 1,000, 10,000\nm = 64 on synthetic data',690,276,500,120,30);
text(design,'50-epoch validation pilot → frozen rates and penalties → up to 1,000 main epochs → guarded test evaluation',72,456,1110,130,29);
footer(design,'Tanh · momentum SGD 0.9 · batch size 64 · 3 data seeds × 2 init seeds');
note(design,'The synthetic teacher has 16 tanh units and input dimension 20. Fashion-MNIST uses 64 train-fitted PCA components. All six pilot attempts must finish for a rate to be eligible. Main runs also have task-specific MAdd ceilings and may finish without convergence. Parameter counts: synthetic 22m+1; Fashion-MNIST 75m+10.');

const synth=page('Synthetic performance against width','n = 1,000 · training and test MSE, plus baseline test MSE');
const sw=data.width.synthetic, cats=sw.network.map(p=>String(p.width));
chart(synth,cats,[series('Network train',sw.network.map(p=>p.train.mean),'#8CAACB'),
  series('Network test',sw.network.map(p=>p.test.mean),color.blue),
  series('Random features test',sw.random_features.map(p=>p.test.mean),color.orange),
  series('Ridge test',sw.linear.map(p=>p.test.mean),color.green),
  series('Noise floor',cats.map(()=>data.noise_variance),'#333333')],'Mean squared error');
footer(synth,'Means over 3 data-seed means; initialization runs averaged first. SDs and paired intervals are in the report.');
note(synth,'Read the test trend together with training fit. The noise floor is '+data.noise_variance.toFixed(6)+'. Excess risk is test MSE minus this variance. Curves show means; they do not display confidence intervals. Do not infer a representation limitation from a capped optimizer. '+data.takeaways[0]);

const fashion=page('Fashion-MNIST performance against width','n = 1,000 · accuracy using the training-fitted 64-component PCA representation');
const fw=data.width.fmnist;
chart(fashion,cats,[series('Network train',fw.network.map(p=>p.train.mean),'#8CAACB'),
  series('Network test',fw.network.map(p=>p.test.mean),color.blue),
  series('Random features test',fw.random_features.map(p=>p.test.mean),color.orange),
  series('Logistic test',fw.linear.map(p=>p.test.mean),color.green)],'Accuracy',{percent:true});
footer(fashion,'Same sampled data and preprocessing for all methods. Wider models still require suitable optimization.');
note(fashion,'Accuracy measures the proportion correctly classified; cross-entropy also measures the quality of predicted probabilities. A model can improve accuracy while worsening calibration/cross-entropy. '+data.takeaways[1]+'\nReport SDs and convergence limitations alongside this mean-only chart.');

const sizes=page('Synthetic performance against training size','m = 64 · held-out MSE with the same validation-selected network rate across n');
const nc=data.learning.map(p=>String(p.n));
const sizeChart=chart(sizes,nc,[series('Network',data.learning.map(p=>p.network.mean),color.blue),
  series('Random features',data.learning.map(p=>p.random_features.mean),color.orange),
  series('Ridge',data.learning.map(p=>p.linear.mean),color.green),
  series('Noise floor',nc.map(()=>data.noise_variance),'#333333')],'Test MSE');
sizeChart.xAxis={title:{text:'Training size n (log-spaced categories)',textStyle:{typeface:'Arial',fontSize:20}},textStyle:{typeface:'Arial',fontSize:20}};
footer(sizes,'Three observed sample sizes support a learning curve, not a precise scaling law or crossover location.');
note(sizes,data.takeaways[2]+'\nThis slide has log-spaced x categories and a linear y scale. The full F3 report figure uses log-log axes. More data can help generalization while making fitting under a fixed compute ceiling harder.');

const diagnosis=page('Controlled diagnoses D1 and D5','Interventions and negative controls; test loss differences relative to each narrow base');
const labels=[['D1_width16','D1: widen 4 → 16'],['D1_width32','D1: widen 4 → 32'],
 ['D1_more_steps','D1: 10× steps'],['D1_more_data','D1: n 10k → 20k'],
 ['D5_width16','D5: widen 2 → 16'],['D5_more_steps','D5: 10× steps']];
const values=[['Controlled change','Mean difference','Paired 95% CI'],...labels.map(([key,label])=>{
  const d=data.diagnoses.cases[key].paired_difference_from_base;
  return [label,d.mean.toFixed(4),d.ci95?'['+d.ci95.map(v=>v.toFixed(4)).join(', ')+']':'not available'];})];
const t=diagnosis.tables.add({rows:values.length,columns:3,left:72,top:205,width:1136,height:365,
  columnWidths:[490,260,386],values});
t.cells.block({row:0,column:0,rowCount:values.length,columnCount:3}).assign({textStyle:{fontFamily:'Arial',fontSize:25,color:color.ink},margins:{left:12,right:12,top:10,bottom:10}});
t.cells.block({row:0,column:0,rowCount:1,columnCount:3}).assign({fill:'#DEE9E1',textStyle:{fontFamily:'Arial',fontSize:25,bold:true,color:color.ink}});
const da=data.diagnoses.cases;
text(diagnosis,`D5 test accuracy: ${(100*da.D5_base.accuracy.test.mean).toFixed(1)}% → ${(100*da.D5_width16.accuracy.test.mean).toFixed(1)}%; higher accuracy did not lower test cross-entropy`,72,585,1136,45,23,true,color.green);
footer(diagnosis,'Negative means lower loss. D1 uses MSE; D5 uses cross-entropy. Capped runs do not prove representation failure.');
note(diagnosis,'Each interval uses three paired data-seed differences after averaging initialization seeds. The narrow-model rate is held fixed when widening, and additional steps are a negative control. D1 widening improves test MSE, while both negative-control intervals include zero. D5 improves training fit and test accuracy despite higher mean test cross-entropy; accuracy does not describe the full quality of predicted probabilities. Inspect gradient traces before accepting a representation-only diagnosis. Two hidden units can feed ten logits, so class count alone is not evidence for D5. See report/figures/M3_diagnoses_test.json for train/test means and exact configs.');

const limits=page('Findings and limits');
let y=188;
for(const value of data.takeaways.slice(0,3)){text(limits,value,72,y,1110,94,28);y+=111;}
text(limits,data.takeaways[3],72,527,1110,106,26,true,color.green);
footer(limits,'3 independent data samples · 50-epoch tuning horizon · random-features rates reused · no raw-pixel sensitivity run');
note(limits,'Conclude with the measured findings rather than a universal claim about width. Main comparisons are conditioned on the optimizer and finite budgets. H2 remains dependent on M5’s measured memorization thresholds. The complete results and all failed attempts are retained in the repository.');
}

if(data.m2_budget_context && sourceSlideCount<8){
  const context=data.m2_budget_context;
  const budget=page('Compute budget context from M2','Synthetic n = 1,000 · test excess risk = MSE minus the same noise variance');
  const values=[['Width','Low SGD','High SGD','GD (all runs)','GD converged'],...context.rows.map(row=>[
    String(row.width),row.M2_sgd_low.mean.toFixed(5),row.M2_sgd_high.mean.toFixed(5),
    row.M2_gd_convergence.mean.toFixed(5),`${row.gd_converged}/6`])];
  const table=budget.tables.add({rows:values.length,columns:5,left:72,top:194,width:1136,height:330,
    columnWidths:[130,240,240,260,266],values});
  table.cells.block({row:0,column:0,rowCount:values.length,columnCount:5}).assign({textStyle:{fontFamily:'Arial',fontSize:25,color:color.ink},margins:{left:12,right:12,top:10,bottom:10}});
  table.cells.block({row:0,column:0,rowCount:1,columnCount:5}).assign({fill:'#DEE9E1',textStyle:{fontFamily:'Arial',fontSize:25,bold:true,color:color.ink}});
  text(budget,`${context.gd_network_converged}/30 GD networks converged; all 6 linear GD fits converged.\nThis does not establish convergence of M3’s original SGD runs.`,72,550,1136,80,27,true,color.green);
  footer(budget,`Low / high ceilings: ${(context.ceilings.low/1e9).toFixed(3)} / ${(context.ceilings.high/1e9).toFixed(3)} billion MAdds. GD also changes rate, momentum and stopping; its means include capped runs.`);
  note(budget,'Source: report/08_compute_budgets.md, analysis/m2_frozen_runs.json and analysis/m2_test_audit.json. M2 freeze commit: '+context.freeze_commit+'. This separate study has 114 evaluated models, each training digest checked for the context table. The 14/36 GD total comprises 8/30 networks and 6/6 linear models. At width 64, more SGD compute reduced training MSE from '+context.width64_train_mse_change.before.toFixed(5)+' to '+context.width64_train_mse_change.after.toFixed(5)+', while test excess risk increased from '+context.width64_test_excess_risk_change.before.toFixed(5)+' to '+context.width64_test_excess_risk_change.after.toFixed(5)+'. This supports distinguishing training progress from generalization. Do not pool these results with M3 or describe the GD/SGD difference as an isolated compute effect.');
}

let sizeSlideNumber=null;
if(data.fmnist_learning){
  const extension=data.fmnist_learning;
  const points=extension.points;
  const size=page('Fashion-MNIST performance against training size','Additional E2.2 comparison · hidden width 64 · same frozen network learning rate');
  chart(size,points.map(p=>String(p.n)),[
    series('Network',points.map(p=>p.network.test.accuracy.mean),color.blue),
    series('Random features',points.map(p=>p.random_features.test.accuracy.mean),color.orange),
    series('Logistic',points.map(p=>p.linear.test.accuracy.mean),color.green)
  ],'Test accuracy',{percent:true,xTitle:'Training size n (log-spaced categories)',height:380});
  const first=points[0].network.test.cross_entropy.mean,last=points.at(-1).network.test.cross_entropy.mean;
  text(size,`Network test cross-entropy: ${first.toFixed(3)} at n=300; ${last.toFixed(3)} at n=10,000`,72,585,1136,45,25,true,color.green);
  footer(size,`Exploratory extension on the same test set · train-fitted PCA changes with n · ${extension.network_converged}/24 networks converged`);
  note(size,'This is the fourth dataset/variable combination: a Fashion-MNIST training-size sweep, not D1 or D5. The original reduced scope omitted it. Four sizes use three data seeds and two initializations per model, with width fixed at 64 and the original validation-selected network rate. Network, random features and logistic use identical data/preprocessing within a cell. Logistic rates and penalties at new sizes were selected using a separate 50-epoch validation-only pilot. The extension has '+extension.pilot_attempts+' pilot attempts and '+extension.final_models+' final models. The final selections and training digests were committed before evaluation: '+extension.audit.freeze_commit+'. The plot shows means; data-seed SDs, paired intervals, actual compute, convergence counts and cross-entropy curves are in report/05b_fmnist_size.md. The x categories are log-spaced sizes. PCA is refitted on each training sample; the nested samples share validation/test images. This is an exploratory extension using the original official test set, not a new independent holdout. Larger n changes per-epoch compute and can trigger the common MAdd ceiling sooner. Do not pool its fresh n=1000 repetitions with the original width sweep.', 'Sources: report/m3_fmnist_size_summary.json; report/05b_fmnist_size.md; results/m3_fmnist_size. Extension freeze commit: '+extension.audit.freeze_commit);
  sizeSlideNumber=presentation.slides.items.length;
}

for(const [index,slide] of presentation.slides.items.entries()){
  const png=await presentation.export({slide,format:'png',scale:1});
  await fs.writeFile(path.join(build,`slide-${index+1}.png`),new Uint8Array(await png.arrayBuffer()));
}
const candidatePath=path.join(build,'candidate.pptx');
await(await PresentationFile.exportPptx(presentation)).save(candidatePath);
let validatedCandidate=candidatePath;
if(sourcePath){
  validatedCandidate=path.join(build,'candidate-with-source-workbooks.pptx');
  execFileSync(process.env.M3_RUNTIME_PYTHON,[path.join(workspaceDir,'report/restore_m3_chart_sources.py'),
    sourcePath,candidatePath,validatedCandidate],{stdio:'inherit'});
}
const finalPath=path.resolve(process.env.M3_FINAL_PPTX || path.join(workspaceDir,'report/slides/m3_capacity.pptx'));
await fs.mkdir(path.dirname(finalPath),{recursive:true});
const receiptPath=path.join(build,'validation.json');
const result=await finalizePresentation({workspaceDir,candidatePath:validatedCandidate,finalPath,
  pythonExecutable:process.env.M3_RUNTIME_PYTHON,
  integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',
    ...(data.m2_budget_context||sourceSlideCount>=8?[6,8]:[6]).flatMap(n=>['--require-native-table-slide',String(n)])],
  explicitTotalSlideCount:presentation.slides.items.length,requiredNativeTableOwnerSlides:data.m2_budget_context||sourceSlideCount>=8?[6,8]:[6],requiredNativeChartOwnerSlides:[3,4,5,...(sizeSlideNumber?[sizeSlideNumber]:[])],
  materializeLiteralChartWorkbooks:true,verifyArtifactToolImport:true,
  fontPolicy:{basis:'design',families:['Arial']},receiptPath});
console.log(JSON.stringify(result,null,2));
