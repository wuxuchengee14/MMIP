"""Create the fictional EriXNet product knowledge base and dialogue QA labels."""
from pathlib import Path
import json
import random

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


TOPICS = ['充電', '螢幕', '網路', 'USB', '配件', '保固', '退貨', '散熱']


def products():
    rng = random.Random(10731)
    for i in range(144):
        name = f"{['北辰','星燈','遠帆','晨峰'][i//36]}{['桌面','通勤','工作站'][i//12%3]} {i%12+1:02d}"
        sku = f'EX-{i+101}'
        watts = rng.choice([45, 65, 85, 100, 120]); monitors = rng.choice([1, 2, 3])
        refresh = rng.choice([30, 60, 120]); network = rng.choice([1, 2.5, 5])
        usb = rng.choice([2, 3, 4, 6]); cable = rng.choice([30, 50, 80, 100, 150])
        warranty = rng.choice([12, 18, 24, 30, 36]); returns = rng.choice([7, 10, 14, 21, 30])
        heat = rng.choice([38, 41, 44, 47, 50]); input_watts = watts + rng.choice([15, 20, 25])
        facts = [
            (str(watts), 'W', f'主機充電功率上限為 {watts} W。', f'供電使用 USB-C PD，建議變壓器至少 {input_watts} W。功率上限指提供給筆電的數值，擴充座本身的耗電另計。主機不支援 USB-C 充電時，即使有供電輸入，也無法替主機充電。高負載時請按主機規格挑選合格線材。'),
            (str(monitors), '台', f'最多可同時連接 {monitors} 台外接螢幕。', f'以單一外接螢幕測試時支援最高 4K {refresh} Hz，多台同步工作時解析度與更新率受主機限制。主機連接埠必須支援影像輸出。先接螢幕並選擇正確輸入來源，再依作業系統的顯示設定選擇鏡像或延伸。'),
            (str(network), 'Gbps', f'有線網路連接埠最高速率為 {network} Gbps。', '以上為連接埠協商速率，實際傳輸受交換器、網路線與對端設備影響。作業系統應允許透過乙太網路連線，若自動協商失敗，可更換網路線，並確認交換器速度與正常工作的連接埠。此欄只描述有線連線。'),
            (str(usb), '個', f'可用於資料傳輸的 USB 埠共有 {usb} 個。', '統計不包含專用的主機連接埠與充電輸入埠。外接儲存裝置應先備份資料，並在拔除前使用作業系統的安全移除功能。有些裝置需要額外供電，請以其標籤所示需求為準。插槽是否共用頻寬與實際速度取決於使用情況。'),
            (str(cable), '公分', f'盒內附的主機連接線長度為 {cable} 公分。', '開箱應先比對紙盒內的配件清單，連接線與產品同一包裝。清單中的長度不包含外接變壓器的電源線。更換線材時需同時留意資料、影音與供電規格，外觀為 USB-C 不代表支援所有功能。請勿用力拉扯連接器。'),
            (str(warranty), '個月', f'有限保固期限為 {warranty} 個月。', '起算日以商城付款憑證上的購買日為準，送修前請準備購買證明與商品序號。保固涵蓋依說明正常使用發生的硬體故障，由服務人員判定。外力傷害與一般耗損項目按受理時核對，不要在送修前自行拆解。'),
            (str(returns), '天', f'到貨隔天起 {returns} 天內可以線上提出退貨申請。', '送件前請準備訂單號及商品完整的配件；線上申請完成後會顯示回收方式。是否核准要等客服檢視，申請與退款是分開的流程。退款回到原付款方式，金融機構入帳時間依該機構作業而定。'),
            (str(heat), '度', f'散熱測試中量得的外殼溫度上限為攝氏 {heat} 度。', '測試時產品平放在硬桌面，通風孔未受遮擋，不能用來推估所有環境中的表面溫度。使用中若有異味、冒煙或持續異常發熱，請中止連接並聯絡商城客服。避免堆疊或遮住散熱面，攜帶前請先讓裝置冷卻。'),
        ]
        yield {'id': sku, 'name': name, 'title': f'{name} 擴充座｜{sku}', 'sections': [
            {'id': f'{sku}-{n+1:02d}', 'topic': label, 'text': evidence + note, 'evidence': evidence,
             'value': value, 'unit': unit}
            for n, (label, (value, unit, evidence, note)) in enumerate(zip(TOPICS, facts))]}


QUESTIONS = [
    ['接筆電充電最多幾瓦？', '這台對主機可提供多少瓦？', '換這台後，PD 對筆電的上限是多少瓦？'],
    ['可以同時接幾台外接螢幕？', '如果用多螢幕，最多能接幾台？', '這款最多能接多少台外部顯示器？'],
    ['有線網路的最高速度是多少 Gbps？', '它的乙太網路埠最快幾 Gbps？', '換這款，最高有線網速幾 Gbps？'],
    ['有幾個能傳資料的 USB 插孔？', '它能傳資料的 USB 埠有多少個？', '這台的 USB 資料埠共有幾個？'],
    ['盒內的主機線長幾公分？', '它附的主機線有多長？用公分回答。', '換這款後，隨盒附的主機線長幾公分？'],
    ['有限保固幾個月？', '那它的保固期限是多久？用月數回答。', '這台的保固有幾個月？'],
    ['到貨後幾天內能申請退貨？', '同一款商品，最晚幾天內可以申請退貨？', '這台的線上退貨窗口是幾天？'],
    ['外殼在散熱測試中最高幾度？', '那實測外殼最高攝氏幾度？', '這款在商城測試會到攝氏幾度？'],
]


def dialogues(catalog, split):
    rng = random.Random(103 if split == 'dev' else 809)
    docs = catalog[:72] if split == 'dev' else catalog[72:]
    pool = rng.sample(docs, 32)
    for i in range(16):
        dia = f'{split}-{i+1:02d}'
        first, second = pool[i*2:i*2+2]
        fields = rng.sample(range(8), 4)
        def turn(question, doc, field, kind):
            fact = doc['sections'][field]
            return {'question':question, 'kind':kind, 'answerable':True,
                    'gold':[{'doc_id':doc['id'], 'section_id':fact['id'],
                             **{k:fact[k] for k in ['value','unit','evidence']}}]}
        yield {'id':dia, 'turns':[
            turn(f"請問 {first['id']}，" + QUESTIONS[fields[0]][0], first, fields[0], 'explicit'),
            turn(QUESTIONS[fields[1]][1], first, fields[1], 'follow_up'),
            turn(f"我改看 {second['name'] if i % 2 else second['id']}。" + QUESTIONS[fields[2]][2], second, fields[2], 'switch'),
            ({'question':'它現在還有多少庫存？' if i % 2 else '可以告訴我這款商品目前的售價嗎？',
              'kind':'unanswerable', 'answerable':False, 'gold':[]}
             if i % 4 in (0, 1) else turn(QUESTIONS[fields[3]][1], second, fields[3], 'follow_up')),
        ]}


def main():
    documents = list(products())
    save(DATA/'catalog.json', documents)
    for split in ['dev','test']:
        save(DATA/f'{split}_qa.json', list(dialogues(documents, split)))
    print(f'{len(documents)} documents, {sum(len(doc["sections"]) for doc in documents)} sections, 32 multi-turn dialogues / 128 QA turns')


if __name__ == '__main__':
    main()
