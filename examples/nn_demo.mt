// nn_demo.mt — train a small neural network from scratch with landlord's nn
// module: layers, a fused loss with its gradient, Adam, and metrics.
//
//   forward -> loss -> backward -> step, repeated; then evaluate and save.
//
// Run from the package root:  spid3r run examples/nn_demo.mt

import "src/lib" as ll;
import { Dense, Tanh, Sequential, Conv2D, Adam } from "src/nn";

fn main() {
    // -----------------------------------------------------------------------
    // 1. XOR as a two-class problem
    // -----------------------------------------------------------------------
    let X = ll.array(list(
        list(0.0, 0.0), list(0.0, 1.0), list(1.0, 0.0), list(1.0, 1.0)
    ), null);
    let y = ll.array(list(0, 1, 1, 0), null);

    let net = new Sequential(list(
        new Dense(2, 8, 11),
        new Tanh(),
        new Dense(8, 2, 12)
    ));
    let params = net.params();
    let opt = new Adam(params, 0.05);

    let epoch = 0;
    let loss = 1.0;
    while epoch < 1500 {
        let logits = net.forward(X);
        let l = ll.loss_cross_entropy(y, logits);
        loss = l["loss"];
        let _g = net.backward(l["grad"]);
        opt.step(params);
        epoch += 1;
    }
    println("final loss: " + string(loss));

    let logits = net.forward(X);
    let pred = ll.argmax(logits, 1);
    println("predictions: " + pred.str());
    println("accuracy: " + string(ll.accuracy(y, pred)));

    // probability of class 1, then a rank metric
    let probs = ll.softmax_rows(logits);
    let p1 = list();
    let i = 0;
    while i < 4 {
        p1.push(probs.data[i * 2 + 1]);
        i += 1;
    }
    let score = ll.array(p1, null);
    println("roc auc: " + string(ll.roc_auc(y, score).unwrap()));

    // -----------------------------------------------------------------------
    // 2. A convolution layer, verified by hand
    // -----------------------------------------------------------------------
    let conv = new Conv2D(1, 1, 2, 1, 0, 0);
    conv.W = ll.array(list(list(1.0), list(1.0), list(1.0), list(1.0)), null);
    conv.b = ll.array(list(list(0.0)), null);
    let img = ll.array(list(list(list(
        list(1.0, 2.0, 3.0), list(4.0, 5.0, 6.0), list(7.0, 8.0, 9.0)
    ))), null);
    println("conv 2x2: " + conv.forward(img).str());

    // -----------------------------------------------------------------------
    // 3. Checkpoint the trained weights and reload them
    // -----------------------------------------------------------------------
    let saved = ll.save_model("examples/nn_demo.json", params, map("epoch", 1500));
    println("saved: " + string(not saved.is_err()));
    let loaded = ll.load_model("examples/nn_demo.json").unwrap();
    println("loaded tensors: " + string(len(loaded["params"])));
}
