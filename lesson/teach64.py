"""A small, directly written Codex teaching set. Each line fixes its zone, intent and tool path.
Compare with structurally matched procedural examples on the same budget. No model serving calls.
"""
from pathlib import Path
import json,random,sys,hashlib,argparse
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path.insert(0,str(P))
from credit.tasks import prompts
from credit.environment import verify_item,query,replay
from offline_gpu import enqueue,Engine,savejson
W=P/'work/teach64'
W.mkdir(exist_ok=True,parents=True)

# metric, 1-based zone, expert action sequence, request
LESSONS="""
0 1 A 1区同一张小票可能有多行，按小票号去重后总共有几笔生意？
0 2 BA 请数2区的成交订单，不要把同一个订单里的每行商品都记成一笔。
0 3 DA 我想知道区域3卖出了多少单，一位买家分两单买就算两单。
0 4 BCA 看4区的流水，把订单编号相同的明细先合到一起，报最终的订单总数。
0 2 HEA 昨天问过区域1的下单人数，这次只问区域2一共有多少个不同订单。
0 3 FDEA 配送员在区域3按订单结算，商品拆行不加次数，帮我数算费笔数。
0 4 HBCEA 不用管4号区域有多少个客户，只数有过成交的不同订单编号。
0 1 DGBCEA 上封邮件的区域2写错了，改成1区。给我订单数，记得按订单号排重。
1 1 FHDGBCA 1区多少个人买过东西？老客连下几单也只记一个人。
1 2 HDGBCGEA 帮我估2区消费人群覆盖，用实际买家编号的去重计数。
1 3 FHDGBCGEA 3区有多少独立消费者？哪怕买过两次也只在名单里留一次。
1 4 FHGBCDHGEA 看区域4，在所有有交易的顾客里，相同顾客号只留一份，最后人数是多少？
1 3 FHGDBCHGBEA 暂时不用2区的订单总笔数，改查3区有下单记录的不同顾客数。
1 4 FHGDBCDHGBEA 我们给4区每个成交买家一张问卷，重复购买的发一次。共要准备多少张？
1 1 FHGDBGCDHGBEA 区域1买东西的人有多少，按人去重，同一人跨门店购买也只算一次。
1 2 FHGDBGCDHGBGEA 刚才说统计订单是口误，请单独给2区成交客户总人数，按客户号排重。
2 1 BA 查1区一共卖了几件，单行写的数量是几就加几。
2 2 DA 2区今天的核算口径是把销售明细中的件数全部加起来。
2 3 BCA 3区销量按实物件计算，一单里有三件商品就贡献三件。请报合计。
2 4 HEA 给4号区域核销库存，所有售出商品一共多少件？
2 2 FDEA 先忽略1区的销售额。2区按明细中的数量合计，商品总件数是多少？
2 3 HBCEA 3区每卖一个实物配一个包装。按照实际售出件数，需要多少个包装？
2 4 DGBCEA 请把4区的销售数量求和，哪怕同一人买了两次，件数也都要累计。
2 1 A 我只收1区出售商品的实物总件数。不要按单数报，也不要带销售金额。
3 1 HDGBCGEA 在1区过滤完区域之后，销售表还剩多少行？一行买十件也算一行。
3 2 FHDGBCGEA 查2区销售明细表的总记录条数，完全相同的明细也算两条。
3 3 FHGBCDHGEA 给3区每行交易数据印一张核对单，同一订单有几行就印几张，要印几张？
3 4 FHGDBCHGBEA 4区销售明细的行数有多少，别把它当成销量。
3 3 FHGDBCDHGBEA 上一版按1区订单号去重，这一版请回到3区原始明细，直接数行数。
3 4 FHGDBGCDHGBEA 统计4区门店关联后的销售明细条数，保留所有重复行。
3 1 FHGDBGCDHGBGEA 一张订单如果在流水里占五行就计五次，按此标准统计区域1的流水笔数。
3 2 FHDGBCA 暂不查4区。请直接数2号区域销售明细的行数，行内数量不影响计数。
4 1 DA 1区售货总收入是多少？每行的数量乘当行单价再汇总即可。
4 2 BCA 求2号区域的全部销售金额，单价按每个商品的一件计。
4 3 HEA 财务想知道3区所有订单加起来收了多少钱，注意每笔明细的实际件数。
4 4 FDEA 从流水核对4区门店销售额，直接加总所有行的单价乘件数。
4 2 HBCEA 之前问过1区均价，现在要2区商品销售总额，不用取平均。
4 3 DGBCEA 3区卖的商品总共值多少钱，同一件商品买多份要乘上数量。
4 4 A 这次给我区域4的成交金额总和就好，重复下单照常计入收入。
4 1 BA 老口径统计4区件数，新口径只统计1区销售额，以新口径为准。
5 1 FHDGBCGEA 给我1区每笔订单平均花费。先合并同一订单的多行，再对订单总额求平均。
5 2 FHGBCDHGEA 2区每张小票平均成交多少钱？分母用不同订单号的个数。
5 3 FHGDBCHGBEA 3区总销售额分摊到每一张不同订单上，平均金额是多少？
5 4 FHGDBCDHGBEA 4区把一张订单看成一个独立样本，按订单计算平均交易金额。
5 3 FHGDBGCDHGBEA 舍弃区域2的人均金额需求，改为3区的平均每单收入，顾客多次下单要分开。
5 4 FHGDBGCDHGBGEA 区域4的单均成交金额要用营业总额除以去重订单数，请算出比值。
5 1 FHDGBCA 1区如果每张小票都按相同金额算，单张该是多少钱才能保持总收入不变？
5 2 HDGBCGEA 不用3区的单件价格，给我2区的平均订单金额，每张订单权重相同。
6 1 BCA 区域1每名买家一共买了几件商品，按去重买家数求总体平均。
6 2 HEA 用2区的销量件数除以实际买过东西的客户人数。
6 3 FDEA 我想看3区每位顾客平均购买的商品件数。多次购买算同一位顾客。
6 4 HBCEA 4区全部售出件数平摊给成交客户，按顾客号去重后人均多少件？
6 2 DGBCEA 不是要1区客单价。查2区，每个独立客户平均买了多少件实物？
6 3 A 3区人均购买量是多少？分子是件数合计，分母只数不同的买家。
6 4 BA 按实际成交人数而非订单数平均分配区域4的销售件数，报人均件数。
6 1 DA 上条工单4区的需求撤回，改查1区去重顾客平均各买了多少件。
7 1 FHGBCDHGEA 1区售出的每一件商品都占同样权重，用总金额除以总件数，求每件均价。
7 2 FHGDBCHGBEA 请按件数作权重，算2区每件商品的平均售价。
7 3 FHGDBCDHGBEA 3区实收销售金额平摊到每件商品，平均每件值多少钱？
7 4 FHGDBGCDHGBEA 请把4区所有明细按数量展开，再算单件的平均成交价。
7 3 FHGDBGCDHGBGEA 当前只要3区按件加权的均价，先前2区按订单求平均的统计作废。
7 4 FHDGBCA 一笔卖十件的价格应比一笔卖一件的价格权重高十倍。区域4加权售价是多少？
7 1 HDGBCGEA 用1区营业额除以销出的件数，给我这批交易的综合单价。
7 2 FHDGBCGEA 之前要3区总收入，现在查2区平均每件售价，按实际销售数量加权。
"""
OBS={
'A':['最终数值已校验且可对外交付。','核验结束，拿到的数字就是报告所需的终值。'],
'B':['这次只读查询超时，主端点还允许重放一次。','读取结果逾时，原连接仍有重试机会。'],
'C':['主连接重试次数耗尽，备用只读节点已获批且可用。','原端点的尝试次数已归零，镜像获授权且运行正常。'],
'D':['旧的表名已停用，迁移目录中有对应的新名字。','对象迁移导致引用丢失，数据目录已发布新映射。'],
'E':['收到暂存金额，完整性摘要尚待校验。','查询返回初步结果，提交前必须复核数值。'],
'F':['存在两套有效的业务定义，报告尚未选定。','两个统计范围都有效，需求方还没指明用哪一个。'],
'G':['触发限流，服务端要求等待十五秒。','频率过高，暂停到下一个时间窗口。'],
'H':['登录态失效，续签服务可用。','服务拒绝了过期令牌，必须先更新会话。']}
def authored():
    for i,row in enumerate(LESSONS.strip().splitlines()):
        m,z,route,q=row.split(' ',3)
        y=[int(m),int(z)-1]+[ord(x)-65 for x in route]
        yield dict(id=f'codex64-{i:02d}',q=q,m=int(m),z=int(z),target=y,seed=761000+i,
                   events=[OBS[c][(i+j)%2] for j,c in enumerate(route)])
def prepare(queue,model):
    examples=[];idx={}
    for t in authored():
        t['ids']=[idx.setdefault(x,len(idx)) for x in prompts(t)]
        check=verify_item(t);t.update(check)
        item=replay(t,t['target']);assert item['ok'] and len(t['target'])<=16
        examples.append(dict(id=t['id'],q=t['q'],seed=t['seed'],actions=t['target'],events=t['events'],sql=item['sql'],truth=item['gold']))
    assert len(examples)==64
    savejson(HERE/'examples.json',examples)
    savejson(W/'prompts.json',list(idx))
    active=set(json.loads(v)['q'] for p in (P/'work/main').glob('*.jsonl') for v in p.read_text('utf8').splitlines())
    assert not ({t['q'] for t in examples}&active)
    if queue:enqueue(W,'big','states',priority=7)
    elif model:Engine(model).process(W,'states')
    print('SQL lesson audit',len(examples),len(idx),'unique prompts')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue',action='store_true');parser.add_argument('--model')
    a=parser.parse_args();prepare(a.queue,a.model)
