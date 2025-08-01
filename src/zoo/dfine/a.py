def test_ssm_mlp():
    d_model, hidden_dim = 256, 1024
    ssm_mlp = SSMMLPBlock(d_model, hidden_dim).cuda()
    x = torch.randn(8, 100, d_model).cuda()  # 模拟输入
    output = ssm_mlp(x)
    print("Output stats:", output.mean(), output.std())

test_ssm_mlp()