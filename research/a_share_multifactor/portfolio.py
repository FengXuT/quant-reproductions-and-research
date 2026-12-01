"""在原研究的 20 个轮换子账户上使用逐日涨跌停价，保留未能卖出的金额。"""
import numpy as np

HOLD=20
MIN_NAMES=40

class Portfolio:
    def __init__(self,n,fee_bp=10):
        self.cash=np.full(HOLD,1/HOLD)
        self.position=np.zeros((HOLD,n))
        self.pending=np.zeros_like(self.position)
        self.fee=fee_bp/10000
        self.turn=0
        self.trace=[]

    def step(self,day,signal,overnight,intraday,buyable,sellable,expired,stamp):
        self.position*=overnight
        self.pending*=overnight
        writeoff=self.position[:,expired].sum()
        self.position[:,expired]=0
        self.pending[:,expired]=0
        opening=self.cash.sum()+self.position.sum()
        buy=sell=blocked_buy=blocked_sell=0.
        n=0
        if signal is not None:
            sleeve=self.turn%HOLD
            idx=np.flatnonzero(np.isfinite(signal))
            n=len(idx)
            target=np.zeros(signal.size)
            if n>=MIN_NAMES:
                count=(n+4)//5
                chosen=idx[np.argsort(-signal[idx],kind="stable")[:count]]
                target[chosen]=(self.cash[sleeve]+self.position[sleeve].sum())/count
            # Rebalancing supersedes this sleeve's old instruction. Other sleeves
            # retry just the unsold amount, including intervening price changes.
            self.pending[sleeve]=np.maximum(self.position[sleeve]-target,0)
            self.pending=np.minimum(self.pending,self.position)
            blocked_sell=self.pending[:,~sellable].sum()
            sold=np.where(sellable,self.pending,0.)
            self.pending-=sold
            self.position-=sold
            self.cash+=sold.sum(axis=1)*(1-self.fee-stamp)
            sell=sold.sum()
            desire=np.maximum(target-self.position[sleeve],0.)
            blocked_buy=desire[~buyable].sum()
            purchases=np.where(buyable,desire,0.)
            amount=purchases.sum()
            if amount>0:
                purchases*=min(1.,max(0,self.cash[sleeve])/(amount*(1+self.fee)))
            buy=purchases.sum()
            self.cash[sleeve]-=buy*(1+self.fee)
            self.position[sleeve]+=purchases
            self.turn+=1
        self.position*=intraday
        self.pending*=intraday
        nav=self.cash.sum()+self.position.sum()
        if not np.isfinite(nav) or nav<=0 or self.cash.min() < -1e-9:
            raise ArithmeticError((day,nav,self.cash.min()))
        self.trace.append((day,nav,self.cash.sum()/nav,buy/opening,sell/opening,
                            (buy*self.fee+sell*(self.fee+stamp))/opening,n,
                            int((self.position.sum(axis=0)>1e-12).sum()),blocked_buy/opening,
                            blocked_sell/opening,writeoff))

